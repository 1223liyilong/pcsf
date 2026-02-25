# -*- coding: utf-8 -*-
"""Budget-aware connected subgraph optimization (Steiner forest w/ split penalty).

This module implements a lightweight, dependency-free approximation to
"Prize-Collecting Steiner Forest" (PCSF) on *edge prizes*.

We optimize a forest F (subset of edges) with the objective:

    maximize   sum_{e in F} prize(e)  -  sum_{e in F} cost(e)  -  mu * max(0, cc(F) - 1)

where cc(F) is the number of connected components induced by selected edges.

Key behaviors:
- Adding a new disconnected component after the first one costs ~mu.
- Merging two existing components gives a +mu gain.
- We also support an optional "terminal coverage" bonus to encourage
  selecting edges that touch query anchors (multi-topic setting).

This is NOT an exact solver. It is a pragmatic greedy algorithm that works
well as a drop-in replacement for "top-K triples" selection in many RAG/KG
pipelines, and it keeps the repo dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


class DSU:
    """A small dynamic disjoint-set union for string node ids."""

    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        # assumes x exists
        p = self.parent[x]
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


@dataclass
class Edge:
    src: str
    dst: str
    rel: str
    prize: float
    cost: float
    idx: int  # index in original list


def count_components(edges: Sequence[Tuple[str, str]]) -> int:
    """Count connected components in an undirected graph induced by edges.

    If edges is empty, returns 0.
    """
    if not edges:
        return 0
    dsu = DSU()
    nodes: Set[str] = set()
    for u, v in edges:
        nodes.add(u)
        nodes.add(v)
        dsu.add(u)
        dsu.add(v)
        dsu.union(u, v)
    roots = {dsu.find(x) for x in nodes}
    return len(roots)


def solve_pcsf_greedy(
    edges: Sequence[Dict],
    *,
    prize_key: str = "score_final",
    base_cost: float = 0.10,
    rel_cost: Optional[Dict[str, float]] = None,
    split_penalty_mu: float = 0.25,
    max_edges: Optional[int] = 120,
    terminals: Optional[Set[str]] = None,
    terminal_bonus: float = 0.0,
) -> Tuple[List[int], Dict[str, float]]:
    """Greedy approximation of edge-prize PCSF.

    Args:
        edges: list of dicts with at least {src,dst,rel, prize_key}.
        prize_key: which field to use as edge prize (should be non-negative-ish).
        base_cost: per-edge cost (lambda). Larger -> smaller subgraphs.
        rel_cost: optional multiplicative factor per relation.
        split_penalty_mu: penalty for having multiple connected components.
        max_edges: hard cap on number of selected edges.
        terminals: anchor nodes (multi-topic). Used only if terminal_bonus>0.
        terminal_bonus: extra prize when an edge newly covers a terminal.

    Returns:
        selected_edge_indices (w.r.t input list), debug stats.
    """
    if rel_cost is None:
        rel_cost = {"ASSOC": 1.0, "CO_OCCUR": 1.15, "TOOL_SIM": 1.15, "FEAT_SIM": 1.10}
    terminals = terminals or set()

    # Build Edge objects
    cand: List[Edge] = []
    for i, e in enumerate(edges):
        try:
            p = float(e.get(prize_key, 0.0))
        except Exception:
            p = 0.0
        if p < 0:
            p = 0.0
        c = float(base_cost) * float(rel_cost.get(str(e.get("rel")), 1.0))
        cand.append(Edge(src=str(e["src"]), dst=str(e["dst"]), rel=str(e.get("rel", "")), prize=p, cost=c, idx=i))

    # Sort by potential (net benefit) descending.
    # Note: an edge with negative (prize-cost) can still be useful to merge components
    # because merging gives +mu. We still keep all edges, just ranked.
    cand.sort(key=lambda x: (x.prize - x.cost), reverse=True)

    selected: List[int] = []
    selected_nodes: Set[str] = set()
    covered_terminals: Set[str] = set()
    dsu = DSU()
    cc = 0  # connected components among selected edges
    total_prize = 0.0
    total_bonus = 0.0
    total_cost = 0.0

    def _delta_for_edge(ed: Edge) -> float:
        nonlocal cc
        u, v = ed.src, ed.dst
        u_in = u in selected_nodes
        v_in = v in selected_nodes

        # terminal coverage bonus (only counts when a terminal is newly introduced)
        bonus = 0.0
        if terminal_bonus > 0.0 and terminals:
            if (u in terminals) and (u not in covered_terminals):
                bonus += terminal_bonus
            if (v in terminals) and (v not in covered_terminals):
                bonus += terminal_bonus

        net = (ed.prize + bonus) - ed.cost

        # Determine component change
        if not u_in and not v_in:
            # starting a brand-new component
            if cc == 0:
                return net
            return net - split_penalty_mu
        if u_in and v_in:
            # either cycle within a component or merge two components
            if dsu.find(u) != dsu.find(v):
                return net + split_penalty_mu
            return net
        # attaching a new node to an existing component
        return net

    def _add_edge(ed: Edge) -> None:
        nonlocal cc, total_prize, total_bonus, total_cost
        u, v = ed.src, ed.dst
        u_in = u in selected_nodes
        v_in = v in selected_nodes

        # maintain node set
        if not u_in:
            selected_nodes.add(u)
            dsu.add(u)
        if not v_in:
            selected_nodes.add(v)
            dsu.add(v)

        # update cc bookkeeping
        if not u_in and not v_in:
            # new component created
            cc = cc + 1
        elif u_in and v_in:
            # maybe merge components
            if dsu.union(u, v):
                cc = max(0, cc - 1)
        else:
            # attach new node to existing component (cc unchanged)
            dsu.union(u, v)

        # apply terminal coverage bonus (must match _delta_for_edge logic)
        bonus = 0.0
        if terminal_bonus > 0.0 and terminals:
            if (u in terminals) and (u not in covered_terminals):
                bonus += terminal_bonus
            if (v in terminals) and (v not in covered_terminals):
                bonus += terminal_bonus

        # mark terminal coverage after accounting bonus
        if terminal_bonus > 0.0 and terminals:
            if u in terminals:
                covered_terminals.add(u)
            if v in terminals:
                covered_terminals.add(v)

        selected.append(ed.idx)
        total_prize += float(ed.prize)
        total_bonus += float(bonus)
        total_cost += float(ed.cost)

    for ed in cand:
        if max_edges is not None and len(selected) >= int(max_edges):
            break
        delta = _delta_for_edge(ed)
        if delta > 1e-12:
            _add_edge(ed)

    # Compute objective for debug
    penalty = 0.0
    if cc > 1:
        penalty = float(split_penalty_mu) * float(cc - 1)
    obj = (total_prize + total_bonus) - total_cost - penalty

    dbg = {
        "selected_edges": float(len(selected)),
        "selected_components": float(cc),
        "total_prize": float(total_prize),
        "total_bonus": float(total_bonus),
        "total_cost": float(total_cost),
        "split_penalty": float(penalty),
        "objective": float(obj),
        "covered_terminals": float(len(covered_terminals)),
        "num_terminals": float(len(terminals)),
    }
    return selected, dbg
