"""
triest_improved.py

Implements fixed-size reservoir sampling (Lecture 4) and TRIÈST-IMPR
(Section 4.2 in De Stefani et al., KDD'16) for lower-variance global and
local triangle estimation over insertion-only edge streams.
"""

from collections import defaultdict
from typing import Dict, Iterator, Optional, Set

from triest_base import (
    Edge,
    ReservoirSampler,
    StreamEvent,
    normalize_edge,
)


class TriestImproved:
    """
    TRIÈST-IMPR algorithm (De Stefani et al., KDD'16, Section 4.2).

    Differences from TRIÈST-BASE:
    1. Calls UPDATECOUNTERS unconditionally for every incoming stream edge before
       deciding whether to insert it into S.
    2. Never decrements counters when an edge is evicted from S.
    3. Performs weighted counter increments with eta^(t) = max{1, (t-1)(t-2) / (M(M-1))}
       and returns the counter value directly as the estimate.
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

        # Global counter tau and per-vertex local counters tau_u
        self.tau: float = 0.0
        self.local_tau: Dict[int, float] = {}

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

    def weight(self) -> float:
        """Return eta^(t) = max{1, [(t-1)(t-2)] / [M(M-1)]}."""
        if self.t <= self.M:
            return 1.0

        num = (self.t - 1) * (self.t - 2)
        den = self.M * (self.M - 1)
        return max(1.0, num / den)

    def update_counters(self, edge: Edge) -> None:
        """
        Weighted UPDATECOUNTERS(+, (u, v)) using eta^(t).
        Finds common neighbors N_{u,v}^S = N_u^S ∩ N_v^S in the current sample G^S
        and increments global and local counters by eta^(t) per triangle.
        """
        u, v = edge
        nu = self.adj.get(u)
        nv = self.adj.get(v)
        if not nu or not nv:
            return

        shared = nu & nv if len(nu) <= len(nv) else nv & nu
        num_triangles = len(shared)
        if num_triangles == 0:
            return

        w = self.weight()
        self.tau += w * num_triangles
        self.local_tau[u] = self.local_tau.get(u, 0.0) + w * num_triangles
        self.local_tau[v] = self.local_tau.get(v, 0.0) + w * num_triangles
        for c in shared:
            self.local_tau[c] = self.local_tau.get(c, 0.0) + w

    def process_edge_insertion(self, u: int, v: int) -> None:
        """Process a single incoming edge insertion (+, (u, v))."""
        if u == v:
            return

        self.t += 1
        edge = normalize_edge(u, v)

        # 1. Update counters unconditionally BEFORE sampling decision
        self.update_counters(edge)

        # 2. Update reservoir sample S without decrementing counters on eviction
        added, evicted = self._sampler.feed(edge)
        if evicted is not None:
            self._remove_from_sample(evicted)
        if added:
            self._add_to_sample(edge)

    def run_stream(self, stream: Iterator[StreamEvent]) -> None:
        """Consume an iterator of stream events."""
        for op, u, v in stream:
            if op != "+":
                raise ValueError(f"TRIÈST-IMPR supports '+' insertions only, got '{op}'.")
            self.process_edge_insertion(u, v)

    def global_triangle_estimate(self) -> float:
        """Return estimated global triangle count directly (unmodified counter)."""
        return self.tau

    def local_triangle_estimate(self, node: int) -> float:
        """Return estimated local triangle count for `node` directly (0 if absent)."""
        return self.local_tau.get(node, 0.0)