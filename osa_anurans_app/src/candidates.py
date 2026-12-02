"""Build per-species queues from similar calls and classifier uncertainty."""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid5

import numpy as np

from .candidate_geometry import score_geometry
from .files import write_json
from .model.dataloader import EmbeddingStore
from .model.model import ProbeArtifact
from .records import EmbeddingRow, LabelCounts
from .scoring import score_candidate, similarity_fraction
from .similarity import cosine_block, rank_similar_windows

logger = logging.getLogger(__name__)
CANDIDATE_NAMESPACE = UUID("dc93d2af-d257-536a-90b8-30fbf6cbe1dd")


def select_pools(similarity, uncertainty, limit, fraction):
    """Take similarity first, then uncertain unique windows; refill shortages."""
    similarity_count = round(limit * fraction)
    chosen = [(window, "similarity", score) for window, score in similarity[:similarity_count]]
    seen = {window for window, _, _ in chosen}
    uncertain = [(window, score) for window, score in uncertainty if window not in seen]
    chosen.extend(
        (window, "uncertainty", score) for window, score in uncertain[: limit - len(chosen)]
    )
    seen = {window for window, _, _ in chosen}
    for window, score in similarity[similarity_count:]:
        if len(chosen) >= limit:
            break
        if window not in seen:
            chosen.append((window, "similarity", score))
            seen.add(window)
    # Refill may add similarity rows after uncertainty; keep the agreed queue order.
    return [item for item in chosen if item[1] == "similarity"] + [
        item for item in chosen if item[1] == "uncertainty"
    ]


def _positive_seeds(rows, labels):
    """Group present consensus by species; multiple windows count as one recording."""
    by_window = {row.window_id: row for row in rows}
    seeds = defaultdict(dict)
    for label in labels:
        if label.response == "present" and label.window_id in by_window:
            seeds[label.species_id][label.window_id] = by_window[label.window_id]
    return seeds


@dataclass(frozen=True)
class SpeciesPools:
    """Eligible candidates and neighbour references for one target species."""

    candidates: list[EmbeddingRow]
    labelled: list[EmbeddingRow]
    unlabelled: list[EmbeddingRow]


def build_species_pools(
    rows: list[EmbeddingRow], resolved: set[str], reference_windows: set[str]
) -> SpeciesPools:
    """Partition rows outside the holdout using the target species' effective labels.

    Resolved references can supply labelled context. Reference windows cannot
    enter the candidate pool or the unlabelled pool for this species.
    """
    candidates = []
    labelled = []
    unlabelled = []
    for row in rows:
        window_id = row.window_id
        is_labelled = window_id in resolved
        if is_labelled:
            labelled.append(row)
        if window_id in reference_windows:
            continue
        candidates.append(row)
        if not is_labelled:
            unlabelled.append(row)
    return SpeciesPools(candidates, labelled, unlabelled)


def _rank_composite(scores, probabilities, vectors, row_index, initial, limit):
    """Select greedily using the nearest labelled or already-selected window."""
    if limit <= 0:
        return [], {}
    initial = set(initial)
    eligible = {window: detail for window, detail in scores if window not in initial}
    windows = sorted(eligible)
    if not windows:
        return [], {}
    indices = [row_index[window] for window in windows]
    candidate_vectors = vectors[indices]
    entropy = np.array([score_candidate(probabilities[window]) for window in windows])
    density = np.array([eligible[window]["density"] for window in windows])
    fixed = 0.5 * entropy + 0.3 * density
    diversity = np.array(
        [
            eligible[window]["diversity"]
            if eligible[window]["nearest_labelled_window_id"] is not None
            else np.inf
            for window in windows
        ]
    )
    for window in sorted(initial):
        distances = (
            1 - cosine_block(candidate_vectors, vectors[row_index[window]][None, :])[:, 0]
        ) / 2
        np.minimum(diversity, distances, out=diversity)

    ranked = []
    details = {}
    for _ in range(min(limit, len(windows))):
        effective = np.where(np.isfinite(diversity), diversity, 0.5)
        composite = fixed + 0.2 * effective
        index = int(composite.argmax())
        window = windows[index]
        score = float(composite[index])
        ranked.append((window, score))
        details[window] = dict(
            eligible[window],
            presence_score=probabilities[window],
            entropy=float(entropy[index]),
            labelled_diversity=eligible[window]["diversity"],
            diversity=float(effective[index]),
            composite_score=score,
        )
        fixed[index] = -np.inf
        distances = (
            1 - cosine_block(candidate_vectors, candidate_vectors[index : index + 1])[:, 0]
        ) / 2
        np.minimum(diversity, distances, out=diversity)
    return ranked, details


def _report_candidate_counts(summary: dict) -> None:
    """Show selected counts once, after the candidate files have been saved."""
    print(flush=True)
    logger.info("Candidate summary")
    logger.info("%-10s %12s %12s", "Species", "Similarity", "Composite")
    for species, counts in summary.items():
        logger.info(
            "%-10s %12d %12d",
            species,
            counts["selected_similarity"],
            counts["selected_uncertainty"],
        )
    logger.info(
        "%-10s %12d %12d",
        "Total",
        sum(counts["selected_similarity"] for counts in summary.values()),
        sum(counts["selected_uncertainty"] for counts in summary.values()),
    )


def write_candidates(
    path: Path,
    rows: list[EmbeddingRow],
    artifact: ProbeArtifact | None,
    batch_size: int,
    candidates_per_species: int = 100,
    *,
    labels: list[LabelCounts],
    reference_seed_pairs: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
    held_out_recordings: set[str] | frozenset[str] = frozenset(),
    similarity_balance: float = 25,
    run_id: str | None = None,
) -> int:
    """Build similarity-first queues; save cloud rows and local selection evidence.

    - Count positive recordings once, using consensus for the selected snapshot.
    - Exclude held-out recordings from both seeds and candidate pools.
    - Similarity always excludes resolved window/species pairs.
    - Both methods exclude supplied reference/template seed pairs from review.
      Keep their embeddings as training examples and similarity seeds.
    - Uncertainty may revisit ordinary annotated pairs, regardless of label count.
    - Keep diagnostic fields separate so publication retains its existing schema.
    """
    if type(candidates_per_species) is not int or candidates_per_species < 1:
        raise ValueError("candidates_per_species must be a positive integer")
    similarity_fraction(0, similarity_balance)
    if batch_size < 1 or not rows:
        raise ValueError("Candidate generation requires rows and a positive batch size")
    if len({row.config_id for row in rows}) != 1:
        raise ValueError("Candidate embeddings must share one configuration")
    if len({row.window_id for row in rows}) != len(rows):
        raise ValueError("Duplicate candidate embedding window IDs")
    eligible = [row for row in rows if row.recording_id not in held_out_recordings]
    seeds = _positive_seeds(eligible, labels)
    resolved = defaultdict(set)
    for label in labels:
        if label.response is not None:
            resolved[label.species_id].add(label.window_id)
    for species in sorted({label.species_id for label in labels} - set(seeds)):
        logger.warning("Skipping %s: no positive seeds outside held-out recordings", species)
    if not seeds:
        raise ValueError("No positive seeds available for candidate generation")
    logger.info("Generating candidates...")
    reference_windows = defaultdict(set)
    for window_id, species in reference_seed_pairs:
        reference_windows[species].add(window_id)
    model_species = set(artifact.species_ids) & seeds.keys() if artifact is not None else set()
    pools_by_species = {
        species: build_species_pools(eligible, resolved[species], reference_windows[species])
        for species in sorted(model_species)
    }
    valid_rows, geometry = (
        score_geometry(eligible, pools_by_species, seeds, batch_size)
        if (pools_by_species)
        else ([], {})
    )
    window_ids = [row.window_id for row in valid_rows]
    row_index = {window: index for index, window in enumerate(window_ids)}
    probabilities = defaultdict(dict)
    if valid_rows:
        for window, species, probability in _iter_probabilities(valid_rows, artifact, batch_size):
            if species in model_species:
                probabilities[species][window] = probability
    timestamp = datetime.now(UTC).isoformat()
    run_id = run_id or (artifact.run_id if artifact is not None else path.parent.name)
    candidates, diagnostics, summary = [], [], {}
    for species in sorted(seeds):
        positive_rows = list(seeds[species].values())
        recording_count = len({row.recording_id for row in positive_rows})
        fraction = (
            similarity_fraction(recording_count, similarity_balance)
            if species in model_species
            else 1.0
        )
        pools = pools_by_species.get(species)
        if pools is None:
            pools = build_species_pools(eligible, resolved[species], reference_windows[species])
        similar, composite, details = [], [], {}
        if scores := geometry.get(species):
            similar = scores.similarity_matches(window_ids)
            initial = [window for window, _ in similar[: round(candidates_per_species * fraction)]]
            composite, details = _rank_composite(
                scores.candidate_scores(window_ids),
                probabilities[species],
                scores.vectors,
                row_index,
                initial,
                candidates_per_species - len(initial),
            )
        elif species not in model_species:
            similar = rank_similar_windows(pools.unlabelled, positive_rows, batch_size)
        selected = select_pools(similar, composite, candidates_per_species, fraction)
        summary[species] = dict(
            eligible_windows=len(pools.candidates),
            labelled_windows=len(pools.labelled),
            unlabelled_windows=len(pools.unlabelled),
            positive_windows=len(positive_rows),
            positive_recordings=recording_count,
            similarity_fraction=fraction,
            requested_similarity=round(candidates_per_species * fraction),
            requested_uncertainty=candidates_per_species - round(candidates_per_species * fraction),
            selected_similarity=sum(method == "similarity" for _, method, _ in selected),
            selected_uncertainty=sum(method == "uncertainty" for _, method, _ in selected),
        )
        for position, (window, method, value) in enumerate(selected):
            candidate = dict(
                candidate_id=str(uuid5(CANDIDATE_NAMESPACE, f"{run_id}:{window}:{species}")),
                window_id=window,
                query_species_id=species,
                created_at=timestamp,
                score=position / max(len(selected) - 1, 1),
                selection_method=method,
            )
            candidates.append(candidate)
            breakdown = details[window] if method == "uncertainty" else {}
            raw_score = breakdown["entropy"] if breakdown else value
            diagnostics.append(dict(candidate, **{method: raw_score}, **breakdown))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            handle.write(json.dumps(candidate, allow_nan=False) + "\n")
    temporary.replace(path)
    write_json(
        path.parent / "candidate-selection.json", dict(species=summary, candidates=diagnostics)
    )
    _report_candidate_counts(summary)
    return len(candidates)


def iter_uncertainty_scores(rows, artifact, batch_size=256):
    """Yield entropy-only scores for comparison with composite ranking."""
    for window, species, probability in _iter_probabilities(rows, artifact, batch_size):
        yield window, species, score_candidate(probability)


def _iter_probabilities(rows, artifact, batch_size):
    if batch_size < 1:
        raise ValueError("Candidate batch size must be positive")
    if not rows:
        raise ValueError("No embedding windows available for candidate generation")
    if any(row.config_id != artifact.config_id for row in rows):
        raise ValueError("Candidate embeddings do not match the probe configuration")
    if len({row.window_id for row in rows}) != len(rows):
        raise ValueError("Duplicate candidate embedding window IDs")

    store = EmbeddingStore()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        probabilities = artifact.predict_probabilities(store.read_batch(batch))
        for row, values in zip(batch, probabilities, strict=True):
            for species, probability in zip(artifact.species_ids, values, strict=True):
                yield row.window_id, species, float(probability)
