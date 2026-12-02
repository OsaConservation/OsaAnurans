"""Share exact cosine blocks across species and candidate scoring components."""

from dataclasses import dataclass

import numpy as np

from .model.dataloader import EmbeddingStore
from .similarity import (
    cosine_block,
    density_percentiles,
    mean_neighbour_distances,
    normalized_batches,
    rank_similarity,
)

MAX_COSINE_PAIRS = 1_000_000


@dataclass
class SpeciesGeometry:
    vectors: np.ndarray
    candidates: np.ndarray
    unlabelled: np.ndarray
    labelled: np.ndarray
    seeds: np.ndarray
    distances: np.ndarray
    neighbour_counts: np.ndarray
    nearest_label: np.ndarray
    label_similarity: np.ndarray
    seed_similarity: np.ndarray

    def observe(self, block, start, recordings):
        end = start + len(block)
        selection = slice(start, end)
        self.distances[selection], self.neighbour_counts[selection] = mean_neighbour_distances(
            block[:, self.unlabelled], recordings[selection], recordings[self.unlabelled]
        )
        if self.labelled.size:
            similarities = block[:, self.labelled]
            closest = similarities.argmax(axis=1)
            self.nearest_label[selection] = self.labelled[closest]
            self.label_similarity[selection] = similarities[np.arange(len(block)), closest]
        if self.seeds.size:
            self.seed_similarity[selection] = block[:, self.seeds].max(axis=1)

    def similarity_matches(self, window_ids):
        if not self.seeds.size:
            return []
        return rank_similarity(
            (window_ids[index], float(self.seed_similarity[index])) for index in self.unlabelled
        )

    def candidate_scores(self, window_ids):
        density = density_percentiles(self.distances, self.distances[self.unlabelled])
        labelled = set(self.labelled)
        for index in self.candidates:
            nearest = self.nearest_label[index]
            if index in labelled:
                nearest = index
                diversity = 0.0
            else:
                diversity = (1 - float(self.label_similarity[index])) / 2 if nearest >= 0 else 0.5
            yield (
                window_ids[index],
                {
                    "density": float(density[index]),
                    "neighbour_count": int(self.neighbour_counts[index]),
                    "nearest_labelled_window_id": window_ids[nearest] if nearest >= 0 else None,
                    "diversity": diversity,
                },
            )


def score_geometry(rows, pools, seeds, batch_size):
    """Score all species with one bounded cosine block in memory at a time."""
    ordered = sorted(rows, key=lambda row: (row.recording_id, row.window_id))
    valid_rows = []
    vectors = None
    for batch, normalized in normalized_batches(ordered, EmbeddingStore(), batch_size):
        if vectors is None:
            vectors = np.empty((len(ordered), normalized.shape[1]), dtype=normalized.dtype)
        start = len(valid_rows)
        valid_rows.extend(batch)
        vectors[start : len(valid_rows)] = normalized
    if not valid_rows:
        return [], {}

    size = len(valid_rows)
    vectors = vectors[:size]
    row_indices = {row.window_id: index for index, row in enumerate(valid_rows)}

    def indices(rows):
        return np.asarray(
            [row_indices[row.window_id] for row in rows if row.window_id in row_indices], dtype=int
        )

    geometry = {
        species: SpeciesGeometry(
            vectors=vectors,
            candidates=indices(pool.candidates),
            unlabelled=np.sort(indices(pool.unlabelled)),
            labelled=indices(sorted(pool.labelled, key=lambda row: row.window_id)),
            seeds=indices(seeds[species].values()),
            distances=np.full(size, np.nan),
            neighbour_counts=np.zeros(size, dtype=int),
            nearest_label=np.full(size, -1, dtype=int),
            label_similarity=np.zeros(size),
            seed_similarity=np.zeros(size),
        )
        for species, pool in pools.items()
    }
    recordings = np.asarray([row.recording_id for row in valid_rows])
    query_size = min(batch_size, max(1, MAX_COSINE_PAIRS // size))
    for start in range(0, size, query_size):
        block = cosine_block(vectors[start : start + query_size], vectors)
        for scores in geometry.values():
            scores.observe(block, start, recordings)
    return valid_rows, geometry
