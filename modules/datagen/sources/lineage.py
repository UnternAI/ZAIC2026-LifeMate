from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping

from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_hash


class SplitManifest(Contract):
    schema_version: str = "1"
    requested_ids: tuple[Nonempty, ...]
    allowed_ids: tuple[Nonempty, ...]
    excluded_ids: tuple[Nonempty, ...]
    exclusion_sets: dict[str, tuple[Nonempty, ...]]
    lineage_edges: tuple[tuple[Nonempty, Nonempty], ...]
    components: dict[str, Digest]

    def digest(self) -> str:
        return canonical_hash(self)

    def component_for(self, source_id: str) -> str:
        return self.components[source_id]


def freeze_sources(
    allowed_ids: Iterable[str],
    exclusion_sets: Mapping[str, Iterable[str]],
    lineage_edges: Iterable[tuple[str, str]],
) -> SplitManifest:

    requested = tuple(sorted(set(allowed_ids)))
    exclusions = {
        name: tuple(sorted(set(ids))) for name, ids in sorted(exclusion_sets.items())
    }
    edges = tuple(sorted({tuple(sorted(edge)) for edge in lineage_edges}))
    nodes = set(requested)
    for name, ids in exclusions.items():
        if not isinstance(name, str) or not name:
            raise ValueError("exclusion names must be nonempty strings")
        nodes.update(ids)
    for edge in edges:
        if len(edge) != 2:
            raise ValueError("lineage edges need exactly two IDs")
        nodes.update(edge)
    if any(not isinstance(node, str) or not node for node in nodes):
        raise ValueError("source IDs must be nonempty strings")
    parent = {node: node for node in nodes}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in edges:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for node in sorted(nodes):
        groups.setdefault(find(node), []).append(node)
    excluded_roots = {find(node) for ids in exclusions.values() for node in ids}
    excluded = tuple(sorted(node for node in nodes if find(node) in excluded_roots))
    components = {
        node: canonical_hash(group) for group in groups.values() for node in group
    }
    return SplitManifest(
        requested_ids=requested,
        allowed_ids=tuple(node for node in requested if node not in excluded),
        excluded_ids=excluded,
        exclusion_sets=exclusions,
        lineage_edges=edges,
        components=components,
    )
