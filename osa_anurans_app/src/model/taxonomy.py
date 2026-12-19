"""Taxonomy projection and partially supervised Focal Tree-Min."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .multilabel import UNKNOWN_TARGET


def read_taxonomy(taxonomy: bytes, catalog: Path, species: tuple[str, ...]) -> dict:
    """Resolve catalog codes using normalized binomials from the supplied tree."""
    def normalized(name):
        return " ".join(name.casefold().split())

    leaves = defaultdict(list)

    def visit(nodes, path=()):
        if not isinstance(nodes, list) or not nodes:
            raise ValueError(f"Expected a nonempty taxonomy list under {path or 'root'}")
        names = set()
        for node in nodes:
            name = node.get("name") if isinstance(node, dict) else None
            if not isinstance(name, str) or not normalized(name) or normalized(name) in names:
                raise ValueError(f"Invalid or duplicate taxon under {path or 'root'}: {name!r}")
            names.add(normalized(name))
            branch = (*path, name)
            if len(branch) < 3:
                visit(node.get("children"), branch)
            elif "children" in node:
                raise ValueError(f"Species must be a leaf: {branch}")
            else:
                leaves[normalized(" ".join(branch[-2:]))].append(branch)

    visit(json.loads(taxonomy))
    names_by_id = defaultdict(set)
    with catalog.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"code", "scientific_name"}.issubset(reader.fieldnames or ()):
            raise ValueError("Species catalog requires tab-separated code and scientific_name")
        for row in reader:
            if row["code"] and row["scientific_name"]:
                names_by_id[row["code"].strip()].add(normalized(row["scientific_name"]))
    resolved = {}
    errors = []
    for code in species:
        names = names_by_id[code]
        paths = leaves[next(iter(names))] if len(names) == 1 else []
        if len(paths) != 1:
            errors.append(f"{code} ({', '.join(sorted(names)) or 'missing catalog name'})")
        else:
            resolved[code] = paths[0]
    if errors:
        raise ValueError("Missing or ambiguous taxonomy mappings: " + ", ".join(errors))
    if len(set(resolved.values())) != len(resolved):
        raise ValueError("Multiple requested catalog IDs map to the same taxonomy leaf")
    return resolved


@dataclass(frozen=True)
class Taxonomy:
    species: tuple[str, ...]
    paths: tuple[tuple[str, ...], ...]

    @classmethod
    def project(cls, mapping: dict, species: tuple[str, ...]):
        leaves = tuple(mapping[code] for code in species)
        groups = sorted({path[:rank] for path in leaves for rank in (1, 2)})
        return cls(species, (*leaves, *groups))

    @property
    def keys(self):
        return (*self.species, *(" / ".join(path) for path in self.paths[len(self.species):]))

    @property
    def ancestors(self):
        index = {path: i for i, path in enumerate(self.paths)}
        return tuple(tuple(index[path[:depth]] for depth in range(1, len(path) + 1))
                     for path in self.paths)

    @property
    def descendants(self):
        return tuple(tuple(i for i, child in enumerate(self.paths) if child[:len(path)] == path)
                     for path in self.paths)

    def targets(self, leaves):
        groups = []
        for path in self.paths[len(self.species):]:
            children = leaves[:, [i for i, leaf in enumerate(self.paths[:len(self.species)])
                                  if leaf[:len(path)] == path]]
            groups.append(np.where((children == 1).any(axis=1), 1,
                                   np.where((children == 0).all(axis=1), 0, UNKNOWN_TARGET)))
        return np.column_stack([leaves, *groups]).astype(np.float32)

    def project_scores(self, scores):
        return np.column_stack([scores[:, indices].min(axis=1) for indices in self.ancestors])

    def close_calls(self, calls):
        return np.column_stack([calls[:, indices].any(axis=1) for indices in self.descendants])


class FocalTreeMin:
    """Select extrema in logit space, then evaluate a stable focal term."""

    def __init__(self, tree: Taxonomy, gamma: float):
        self.ancestors = tree.ancestors
        self.descendants = tree.descendants
        self.gamma = gamma
        self.rank_columns = {
            rank: [column for column, path in enumerate(tree.paths) if len(path) == depth]
            for depth, rank in enumerate(("family", "genus", "species"), 1)
        }
        self.loss_totals = {}
        self.target_counts = {}

    def __call__(self, logits, targets):
        known = targets >= 0
        if not known.any():
            return logits.reshape(-1)[:0].sum()

        lower = logits.masked_fill(~known, torch.inf)
        upper = logits.masked_fill(~known, -torch.inf)
        minima = torch.stack([lower[:, nodes].amin(dim=1) for nodes in self.ancestors], dim=1)
        maxima = torch.stack([upper[:, nodes].amax(dim=1) for nodes in self.descendants], dim=1)

        def focal(signed):
            return -F.logsigmoid(signed) * torch.sigmoid(-signed).pow(self.gamma)

        # Each supervised node includes itself. Empty paths can only occur for masked nodes.
        positive = focal(minima.masked_fill(~known, 0))
        negative = focal(-maxima.masked_fill(~known, 0))
        terms = targets * positive + (1 - targets) * negative
        for rank, columns in self.rank_columns.items():
            mask = known[:, columns]
            total = terms.detach()[:, columns].masked_fill(~mask, 0).sum()
            self.loss_totals[rank] = self.loss_totals.get(rank, 0) + total
            self.target_counts[rank] = self.target_counts.get(rank, 0) + mask.sum()
        return terms[known].mean()

    def loss_by_rank(self):
        counts = {rank: int(value.item()) for rank, value in self.target_counts.items()}
        return {
            rank: {"supervised_terms": count,
                   "mean_loss": self.loss_totals[rank].item() / count if count else None}
            for rank, count in counts.items()
        }
