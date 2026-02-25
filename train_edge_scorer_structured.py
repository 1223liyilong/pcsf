# -*- coding: utf-8 -*-
"""Train an edge scorer with PCSF-in-the-loop structured loss.

Why this script exists
----------------------
The main retrieval pipeline selects a subgraph via heuristics or reranking.
If you want to "upgrade top-K" to a *budgeted connected subgraph optimizer* and
also *train* such that connectivity/structure matters, you need an objective
that depends on the optimizer's output.

This script implements a pragmatic variant of structured learning:
1) Build candidate triples for a query (same as subgraph_keyword_spread.py).
2) Build a weak reference edge set (F_ref) using qrels:
   ASSOC edges whose dst tool is relevant are treated as positive evidence.
3) Compute model prizes for each edge; run greedy PCSF to obtain F_star.
4) Optimize a structured hinge loss:

   L = relu( margin(F_star,F_ref) + S(F_star) - S(F_ref) )

   S(F)=sum(prize(e)) - lambda|F| - mu*max(0,cc(F)-1)

Plus an auxiliary edge-wise BCE loss.

Notes
-----
- The PCSF solver is discrete; we do NOT backprop through the solver.
  The structured hinge provides a valid subgradient on edge prizes.
- This is intentionally lightweight (no text encoder) to keep the repo simple.
  Replace EdgeScorer with your own model later.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from pcsf_opt import solve_pcsf_greedy, count_components
from edge_scorer import EdgeScorer, triple_to_features

# Reuse the existing data / graph utilities
from subgraph_keyword_spread import (
    GraphIndex,
    build_value_index,
    rule_match_seeds,
    load_queries_tsv,
    load_qrels,
    graph_spread_and_rank,
)


def build_ref_edges(triples: List[dict], gi: GraphIndex, pos_docids: Set[int], max_per_tool: int = 3) -> Set[int]:
    """Weak supervision: mark ASSOC triples that point to relevant tools as reference edges."""
    by_tool: Dict[int, List[Tuple[int, float]]] = {}
    for i, t in enumerate(triples):
        if t.get("rel") != "ASSOC":
            continue
        dst = str(t.get("dst"))
        if gi.node.get(dst, {}).get("type") != "tool":
            continue
        docid = gi.tool_docid(dst)
        if docid not in pos_docids:
            continue
        sc = float(t.get("score_graph", 0.0))
        by_tool.setdefault(docid, []).append((i, sc))

    ref: Set[int] = set()
    for docid, items in by_tool.items():
        items.sort(key=lambda x: -x[1])
        for i, _ in items[:max_per_tool]:
            ref.add(i)
    return ref


def score_forest(
    prizes: torch.Tensor,
    selected: List[int],
    edges_uv: List[Tuple[str, str]],
    rels: List[str],
    *,
    base_cost: float,
    rel_cost: Dict[str, float],
    mu: float,
) -> Tuple[torch.Tensor, int]:
    """Compute S(F) and cc(F) for a selected edge set.

    This mirrors the inference-time objective:
        S(F)=sum(prize) - sum(base_cost*rel_cost[rel]) - mu*max(0,cc(F)-1)
    """
    if not selected:
        return prizes.new_tensor(0.0), 0
    sel_pr = prizes[selected].sum()
    cc = count_components([edges_uv[i] for i in selected])
    penalty = 0.0
    if cc > 1:
        penalty = mu * float(cc - 1)

    # relation-weighted cost (aligned with inference)
    total_cost = 0.0
    for i in selected:
        r = str(rels[i])
        total_cost += float(base_cost) * float(rel_cost.get(r, 1.0))

    score = sel_pr - float(total_cost) - float(penalty)
    return score, cc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="global_graph_aug.json")
    ap.add_argument("--train_query_path", default="train.query.txt")
    ap.add_argument("--qrels_path", default="qrels.train.tsv")
    ap.add_argument("--out_dir", default=os.path.join("checkpoints", "edge_scorer_struct"))

    # Candidate generation (same knobs as retrieval; keep moderate for training speed)
    ap.add_argument("--topM", type=int, default=80)
    ap.add_argument("--max_triples", type=int, default=400)
    ap.add_argument("--hop2_alpha", type=float, default=0.25)
    ap.add_argument("--sim_alpha", type=float, default=0.15)

    # PCSF objective
    ap.add_argument("--pcsf_max_edges", type=int, default=120)
    ap.add_argument("--pcsf_edge_cost", type=float, default=0.10)
    ap.add_argument("--pcsf_split_penalty", type=float, default=0.25)
    ap.add_argument("--pcsf_cost_assoc", type=float, default=1.0)
    ap.add_argument("--pcsf_cost_cooccur", type=float, default=1.15)
    ap.add_argument("--pcsf_cost_toolsim", type=float, default=1.15)
    ap.add_argument("--pcsf_cost_featsim", type=float, default=1.10)

    # Structured margin weights (paper-style Delta normalization)
    ap.add_argument("--omega_fp", type=float, default=0.05)  # penalty for extra edges
    ap.add_argument("--omega_fn", type=float, default=0.10)  # penalty for missing ref edges
    ap.add_argument("--omega_cc", type=float, default=0.05)  # penalty for cc mismatch

    # Loss balancing
    ap.add_argument("--bce_weight", type=float, default=0.5)
    ap.add_argument("--bce_eps", type=float, default=1e-8)

    # Optimization
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(int(args.seed))

    gi = GraphIndex(json.loads(Path(args.graph).read_text(encoding="utf-8")))
    value_index = build_value_index(gi)
    qrels = load_qrels(args.qrels_path)
    qids, queries = load_queries_tsv(args.train_query_path)

    model = EdgeScorer().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    rel_cost = {
        "ASSOC": float(args.pcsf_cost_assoc),
        "CO_OCCUR": float(args.pcsf_cost_cooccur),
        "TOOL_SIM": float(args.pcsf_cost_toolsim),
        "FEAT_SIM": float(args.pcsf_cost_featsim),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    global_step = 0
    for ep in range(int(args.epochs)):
        model.train()
        losses = []
        skipped = 0
        pbar = tqdm(list(zip(qids, queries)), desc=f"train ep{ep+1}")
        opt.zero_grad(set_to_none=True)

        for qid, q in pbar:
            pos = qrels.get(int(qid), set())
            if not pos:
                skipped += 1
                continue

            seeds = rule_match_seeds(q, value_index, max_hits=40)
            if not seeds:
                skipped += 1
                continue

            _, triples = graph_spread_and_rank(
                gi, q, seeds,
                hop2_alpha=float(args.hop2_alpha),
                sim_alpha=float(args.sim_alpha),
                topM=int(args.topM),
                topK=200,  # only for internal spreading
                max_triples=int(args.max_triples),
            )
            if not triples:
                skipped += 1
                continue

            # Weak reference edges from qrels
            ref = build_ref_edges(triples, gi, pos_docids=pos, max_per_tool=3)
            if not ref:
                skipped += 1
                continue

            # Feature tensor
            feats = torch.tensor([triple_to_features(t) for t in triples], dtype=torch.float32, device=args.device)
            logits = model(feats).squeeze(-1)
            prizes = model.logits_to_prize(logits)

            # Build a lightweight list for solver using prizes (detached)
            prizes_np = prizes.detach().cpu().tolist()
            solver_edges = []
            edges_uv = []
            rels = []
            for t, pr in zip(triples, prizes_np):
                solver_edges.append({"src": t["src"], "dst": t["dst"], "rel": t.get("rel"), "score_final": float(pr)})
                edges_uv.append((str(t["src"]), str(t["dst"])))
                rels.append(str(t.get("rel", "")))

            sel, _dbg = solve_pcsf_greedy(
                solver_edges,
                prize_key="score_final",
                base_cost=float(args.pcsf_edge_cost),
                rel_cost=rel_cost,
                split_penalty_mu=float(args.pcsf_split_penalty),
                max_edges=int(args.pcsf_max_edges),
                terminals=set(seeds.keys()),
                terminal_bonus=0.0,
            )
            sel_set = set(sel)

            # Build a reference selection list (keep as given)
            ref_list = sorted(ref)
            ref_set = set(ref_list)

            S_star, cc_star = score_forest(
                prizes,
                sel,
                edges_uv,
                rels,
                base_cost=float(args.pcsf_edge_cost),
                rel_cost=rel_cost,
                mu=float(args.pcsf_split_penalty),
            )
            S_ref, cc_ref = score_forest(
                prizes,
                ref_list,
                edges_uv,
                rels,
                base_cost=float(args.pcsf_edge_cost),
                rel_cost=rel_cost,
                mu=float(args.pcsf_split_penalty),
            )

            # paper-style normalized structural discrepancy:
            # Delta = omega_fp * |F\F_ref|/B + omega_fn * |F_ref\F|/|F_ref| + omega_cc * |cc(F)-cc(F_ref)|/|U(q)|
            fp = len(sel_set - ref_set)
            fn = len(ref_set - sel_set)
            B = max(1, int(args.pcsf_max_edges))
            ref_size = max(1, len(ref_set))

            # U(q): terminals used by the solver + positive tools touched by reference edges.
            ref_tools = {
                str(triples[i].get("dst"))
                for i in ref_set
                if str(triples[i].get("rel")) == "ASSOC"
            }
            terminals_u = set(seeds.keys()) | ref_tools
            u_size = max(1, len(terminals_u))

            margin = (
                float(args.omega_fp) * (float(fp) / float(B))
                + float(args.omega_fn) * (float(fn) / float(ref_size))
                + float(args.omega_cc) * (float(abs(cc_star - cc_ref)) / float(u_size))
            )
            loss_struct = F.relu(prizes.new_tensor(margin) + S_star - S_ref)

            # auxiliary BCE on s_final in [0,1] with epsilon stabilization
            y = torch.zeros_like(logits)
            if ref_set:
                idx = torch.tensor(sorted(ref_set), dtype=torch.long, device=args.device)
                y.index_fill_(0, idx, 1.0)
            s_final = torch.sigmoid(logits)
            eps = float(args.bce_eps)
            bce = -torch.mean(
                y * torch.log(s_final + eps)
                + (1.0 - y) * torch.log(1.0 - s_final + eps)
            )
            loss = loss_struct + float(args.bce_weight) * bce

            (loss / float(args.grad_accum)).backward()
            losses.append(float(loss.detach().cpu().item()))

            global_step += 1
            if global_step % int(args.grad_accum) == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            if len(losses) % 50 == 0:
                pbar.set_postfix({
                    "loss": sum(losses[-50:]) / max(1, len(losses[-50:])),
                    "skip": skipped,
                    "|F*|": len(sel),
                    "|Fref|": len(ref_set),
                    "cc*": cc_star,
                })

        # flush optimizer if grads remain
        if global_step % int(args.grad_accum) != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        avg = sum(losses) / max(1, len(losses))
        ckpt = {
            "epoch": ep + 1,
            "global_step": global_step,
            "state_dict": model.state_dict(),
            "avg_loss": avg,
        }
        torch.save(ckpt, out_dir / f"edge_scorer_ep{ep+1}.pt")
        print(f"[ep{ep+1}] avg_loss={avg:.4f}  skipped={skipped}")


if __name__ == "__main__":
    main()
