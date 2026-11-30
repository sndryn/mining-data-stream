"""
triest_base.py

Implements fixed-size reservoir sampling (Lecture 4) and TRIÈST-BASE
(Algorithm 1 in De Stefani et al., KDD'16) for estimating global and local
triangles over an insertion-only edge stream.
"""

from collections import defaultdict
import gzip
from pathlib import Path
import random
from typing import Dict, Iterator, List, Optional, Set, Tuple, Union

Edge = Tuple[int, int]
StreamEvent = Tuple[str, int, int]


def normalize_edge(u: int, v: int) -> Edge:
    """Return an undirected edge in canonical form (min_id, max_id)."""
    return (u, v) if u < v else (v, u)


def stream_edges_from_file(filepath: Union[str, Path]) -> Iterator[StreamEvent]:
    """
    Lazily yield unique undirected edge insertions ('+', u, v) from an edge-list file.
    Skips empty lines, '#' comments, self-loops (u == v), and duplicate undirected
    edges (e.g., both u->v and v->u in directed SNAP files), matching Section 2
    of the TRIÈST paper.
    """
    path = Path(filepath)
    open_fn = gzip.open if path.suffix == ".gz" else open
    seen_edges: Set[Edge] = set()

    with open_fn(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split()
            if len(parts) < 2:
                continue

            u, v = int(parts[0]), int(parts[1])
            if u == v:
                continue

            edge = normalize_edge(u, v)
            if edge in seen_edges:
                continue

            seen_edges.add(edge)
            yield ("+", edge[0], edge[1])


class ReservoirSampler:
    """
    Fixed-size reservoir sampling over a stream of unknown length (Lecture 4).
    Maintains up to `capacity` (M) items such that each of the first `t` items
    seen so far is included with probability `min(1, capacity / t)`.
    """

    def __init__(self, capacity: int, seed: Optional[int] = None) -> None:
        if capacity < 1:
            raise ValueError("Reservoir capacity must be >= 1.")
        self.capacity = capacity
        self.seen: int = 0
        self.items: List[Edge] = []
        self._rng = random.Random(seed)

    def feed(self, item: Edge) -> Tuple[bool, Optional[Edge]]:
        """
        Process one incoming stream item.
        Returns `(added, evicted)` where `evicted` is the replaced item (if any).
        """
        self.seen += 1
        t = self.seen

        if t <= self.capacity:
            self.items.append(item)
            return True, None

        if self._rng.random() < (self.capacity / t):
            idx = self._rng.randrange(self.capacity)
            evicted = self.items[idx]
            self.items[idx] = item
            return True, evicted

        return False, None


class TriestBase:
    """
    TRIÈST-BASE algorithm (De Stefani et al., KDD'16, Section 4.1 & Algorithm 1).
    Updates global and local counters by +/-1 when edges enter or leave sample S,
    and scales the final sample counts by xi^(t).
    """

    def __init__(self, max_sample_edges: int, seed: Optional[int] = None) -> None:
        if max_sample_edges < 6:
            raise ValueError("max_sample_edges (M) should be >= 6 as assumed in TRIÈST.")

        self.M: int = max_sample_edges
        self.t: int = 0
        self._sampler = ReservoirSampler(capacity=max_sample_edges, seed=seed)

        # Subgraph G^S induced by the edges currently in sample S
        self.sample_edges: Set[Edge] = set()
        self.adj: Dict[int, Set[int]] = defaultdict(set)

        # Global counter tau and active per-vertex local counters tau_u in G^S
        self.tau: int = 0
        self.local_tau: Dict[int, int] = {}

    def _add_to_sample(self, edge: Edge) -> None:
        u, v = edge
        self.sample_edges.add(edge)
        self.adj[u].add(v)
        self.adj[v].add(u)

    def _remove_from_sample(self, edge: Edge) -> None:
        u, v = edge
        self.sample_edges.discard(edge)

        nu = self.adj.get(u)
        if nu is not None:
            nu.discard(v)
            if not nu:
                del self.adj[u]

        nv = self.adj.get(v)
        if nv is not None:
            nv.discard(u)
            if not nv:
                del self.adj[v]

    def _update_local_counter(self, node: int, delta: int) -> None:
        """Update tau_node by `delta`; destroy counter if it drops to 0."""
        updated = self.local_tau.get(node, 0) + delta
        if updated == 0:
            self.local_tau.pop(node, None)
        else:
            self.local_tau[node] = updated

    def update_counters(self, sign: str, edge: Edge) -> None:
        """
        UPDATECOUNTERS(sign, (u, v)).
        Updates global and local counters for triangles in G^S sharing `edge`
        via common sample neighbors N_{u,v}^S = N_u^S ∩ N_v^S.
        """
        if sign == "+":
            delta = 1
        elif sign == "-":
            delta = -1
        else:
            raise ValueError(f"Invalid sign '{sign}'; expected '+' or '-'.")

        u, v = edge
        nu = self.adj.get(u)
        nv = self.adj.get(v)
        if not nu or not nv:
            return

        shared = nu & nv if len(nu) <= len(nv) else nv & nu
        num_triangles = len(shared)
        if num_triangles == 0:
            return

        self.tau += delta * num_triangles
        self._update_local_counter(u, delta * num_triangles)
        self._update_local_counter(v, delta * num_triangles)
        for c in shared:
            self._update_local_counter(c, delta)

    def sample_edge(self, edge: Edge, t: int) -> bool:
        """
        SAMPLEEDGE((u, v), t).
        Determines if `edge` enters sample S at step `t`, decrementing counters
        for any evicted edge before removing it from G^S.
        """
        if t <= self.M:
            self._sampler.feed(edge)
            return True

        added, evicted = self._sampler.feed(edge)
        if added and evicted is not None:
            self.update_counters("-", evicted)
            self._remove_from_sample(evicted)
            return True

        return False

    def process_edge_insertion(self, u: int, v: int) -> None:
        """Process a single incoming edge insertion (+, (u, v))."""
        if u == v:
            return

        self.t += 1
        edge = normalize_edge(u, v)

        if self.sample_edge(edge, self.t):
            self._add_to_sample(edge)
            self.update_counters("+", edge)

    def run_stream(self, stream: Iterator[StreamEvent]) -> None:
        """Consume an iterator of stream events."""
        for op, u, v in stream:
            if op != "+":
                raise ValueError(f"TRIÈST-BASE supports '+' insertions only, got '{op}'.")
            self.process_edge_insertion(u, v)

    def scaling_factor(self) -> float:
        """Return xi^(t) = max{1, [t(t-1)(t-2)] / [M(M-1)(M-2)]}."""
        if self.t <= self.M or self.M < 3:
            return 1.0

        num = self.t * (self.t - 1) * (self.t - 2)
        den = self.M * (self.M - 1) * (self.M - 2)
        return max(1.0, num / den)

    def global_triangle_estimate(self) -> float:
        """Return estimated global triangle count at step t."""
        return self.scaling_factor() * self.tau

    def local_triangle_estimate(self, node: int) -> float:
        """Return estimated number of triangles incident to `node` at step t."""
        return self.scaling_factor() * self.local_tau.get(node, 0)