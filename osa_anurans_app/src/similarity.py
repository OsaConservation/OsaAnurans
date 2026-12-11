"""Exact cosine search over local vectors; no persistent vector index needed."""

import logging

import numpy as np

from .model.dataloader import EmbeddingStore

logger = logging.getLogger(__name__)


def normalized_vectors(rows, store):
    """Return unit vectors and their rows; skip zero vectors, reject invalid data."""
    vectors = store.read_batch(rows).astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    valid = norms > 0
    if not valid.all():
        logger.warning(
            "Skipping zero-norm embeddings in cosine-based selection: %s",
            ", ".join(row.window_id for row, keep in zip(rows, valid, strict=True) if not keep),
        )
    return [row for row, keep in zip(rows, valid, strict=True) if keep], vectors[valid] / norms[
        valid, None
    ]


def normalized_batches(rows, store, batch_size):
    """Read and normalize nonempty embedding batches in input order."""
    for start in range(0, len(rows), batch_size):
        batch, vectors = normalized_vectors(rows[start : start + batch_size], store)
        if batch:
            yield batch, vectors


def cosine_block(queries, references):
    """Compare two batches of unit vectors, clipping floating-point roundoff."""
    similarities = queries @ references.T
    return np.clip(similarities, -1.0, 1.0, out=similarities)


def rank_similarity(matches):
    """Order seed matches highest first with a stable window-ID tie-break."""
    return sorted(matches, key=lambda item: (-item[1], item[0]))


def mean_neighbour_distances(similarities, query_recordings, reference_recordings, *, k=10):
    """Find the nearest window per other recording, then average the closest k.

    Reference columns must be grouped by recording. Each query receives its
    mean cosine distance and neighbour count. No neighbours yields NaN and 0.
    """
    if not len(reference_recordings):
        return np.full(len(similarities), np.nan), np.zeros(len(similarities), dtype=int)
    starts = np.r_[0, np.flatnonzero(reference_recordings[1:] != reference_recordings[:-1]) + 1]
    by_recording = np.maximum.reduceat(similarities, starts, axis=1)
    by_recording[query_recordings[:, None] == reference_recordings[starts]] = -np.inf
    count = min(k, len(starts))
    top = np.partition(by_recording, -count, axis=1)[:, -count:]
    valid = np.isfinite(top)
    neighbours = valid.sum(axis=1)
    totals = np.where(valid, 1 - top, 0.0).sum(axis=1)
    means = np.divide(totals, neighbours, out=np.full(len(totals), np.nan), where=neighbours > 0)
    return means, neighbours


def density_percentiles(distances, reference_distances):
    """Rank shorter distances higher using midpoint ranks in the unlabelled pool."""
    reference = np.sort(reference_distances[np.isfinite(reference_distances)])
    scores = np.full(len(distances), 0.5)
    if len(reference) < 2 or reference[0] == reference[-1]:
        return scores
    valid = np.isfinite(distances)
    left = np.searchsorted(reference, distances[valid], side="left")
    right = np.searchsorted(reference, distances[valid], side="right")
    rank = (left + right - 1) / 2
    scores[valid] = np.clip(1 - rank / (len(reference) - 1), 0.0, 1.0)
    return scores


def rank_similar_windows(rows, seeds, batch_size=256):
    """Rank by maximum seed cosine similarity, excluding the seed windows.

    - Batch both dimensions to bound temporary matrix memory.
    - Return (window ID, similarity), highest first; ties use window ID.
    """
    if batch_size < 1:
        raise ValueError("Similarity batch size must be positive")
    if not rows or not seeds:
        return []
    if len({row.config_id for row in [*rows, *seeds]}) != 1:
        raise ValueError("Similarity embeddings must share one configuration")
    store = EmbeddingStore()
    seed_ids = {row.window_id for row in seeds}
    seed_batches = [vectors for _, vectors in normalized_batches(seeds, store, batch_size)]
    if not seed_batches:
        logger.warning("No nonzero positive seeds available for similarity search")
        return []
    eligible = [row for row in rows if row.window_id not in seed_ids]
    ranked = []
    for batch, vectors in normalized_batches(eligible, store, batch_size):
        scores = np.full(len(batch), -np.inf)
        for seed_vectors in seed_batches:
            scores = np.maximum(scores, cosine_block(vectors, seed_vectors).max(axis=1))
        ranked.extend(
            (row.window_id, float(score)) for row, score in zip(batch, scores, strict=True)
        )
    return rank_similarity(ranked)
