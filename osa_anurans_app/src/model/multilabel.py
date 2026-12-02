"""Sparse multilabel targets and recording coverage for saved annotations."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..annotations import load_reference_seed_pairs
from ..records import EmbeddingRow, LabelCounts

UNKNOWN_TARGET = -1


@dataclass(frozen=True)
class MultilabelDataset:
    """Index annotated windows without reading their audio or embedding vectors.

    Only observed pairs are stored. A missing pair or a tied vote has an unknown
    target. The snapshot retains the original answers when available.
    """

    config_id: str
    snapshot: Path
    rows: dict[str, EmbeddingRow]
    labels: dict[tuple[str, str], LabelCounts]
    species_ids: tuple[str, ...]
    reference_seed_pairs: frozenset[tuple[str, str]]
    embedding_windows: int
    unmatched_windows: int
    unmatched_pairs: int

    def target(self, window_id: str, species_id: str) -> int | None:
        """Return 1 for present, 0 for absent, or None for unknown."""
        label = self.labels.get((window_id, species_id))
        response = label.response if label else None
        if response is None:
            return None
        return int(response == "present")


def build_multilabel_dataset(
    rows: list[EmbeddingRow],
    labels: list[LabelCounts],
    *,
    config_id: str,
    snapshot: Path,
) -> MultilabelDataset:
    """Join validated snapshot counts to the selected catalog embedding rows."""
    annotated_windows = {label.window_id for label in labels}
    matched_rows = {row.window_id: row for row in rows if row.window_id in annotated_windows}
    matched_labels = {
        (label.window_id, label.species_id): label
        for label in labels
        if label.window_id in matched_rows
    }
    return MultilabelDataset(
        config_id=config_id,
        snapshot=snapshot.resolve(),
        rows=matched_rows,
        labels=matched_labels,
        species_ids=tuple(sorted({label.species_id for label in labels})),
        reference_seed_pairs=frozenset(
            load_reference_seed_pairs(snapshot).intersection(matched_labels)
        ),
        embedding_windows=len(rows),
        unmatched_windows=len(annotated_windows) - len(matched_rows),
        unmatched_pairs=len(labels) - len(matched_labels),
    )


@dataclass(frozen=True)
class SpeciesCoverage:
    species_id: str
    present_windows: int
    absent_windows: int
    unknown_observed_windows: int
    unassessed_windows: int
    present_recordings: int
    absent_recordings: int


def recording_coverage(dataset: MultilabelDataset) -> list[SpeciesCoverage]:
    """Count targets and distinct recordings per species among matched windows."""
    windows = Counter()
    recordings = defaultdict(set)
    for (window_id, species_id), label in dataset.labels.items():
        response = label.response
        key = (species_id, response)
        windows[key] += 1
        if response is not None:
            recordings[key].add(dataset.rows[window_id].recording_id)

    coverage = []
    for species_id in dataset.species_ids:
        present = windows[species_id, "present"]
        absent = windows[species_id, "absent"]
        unknown = windows[species_id, None]
        coverage.append(
            SpeciesCoverage(
                species_id=species_id,
                present_windows=present,
                absent_windows=absent,
                unknown_observed_windows=unknown,
                unassessed_windows=len(dataset.rows) - present - absent - unknown,
                present_recordings=len(recordings[species_id, "present"]),
                absent_recordings=len(recordings[species_id, "absent"]),
            )
        )
    return coverage
