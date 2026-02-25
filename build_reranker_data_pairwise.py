# -*- coding: utf-8 -*-
"""Build pairwise training data for a cross-encoder reranker that reranks TOOLS.

This script uses the existing graph retriever to generate hard negatives:
- For each query, run graph_spread_and_rank to get top-N candidate tools
- Positives come from qrels (docid -> tool_id)
- Negatives: hard negatives from top candidates not in positives + random negatives

Output: JSONL lines with fields:
  {qid, query, pos_tool_id, neg_tool_id, pos_text, neg_text, neg_type}

Example:
  python build_reranker_data_pairwise.py --graph global_graph_aug.json \
    --query_path train.query.txt --qrels_path qrels.train.tsv \
    --out_path cache/reranker_train_pairwise.jsonl
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

from subgraph_keyword_spread import (
    GraphIndex,
    load_queries_tsv,
    load_qrels,
    build_value_index,
    rule_match_seeds,
    graph_spread_and_rank,
    build_tool_text,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="global_graph_aug.json")
    ap.add_argument("--query_path", default="train.query.txt")
    ap.add_argument("--qrels_path", default="qrels.train.tsv")
    ap.add_argument("--out_path", default="cache/reranker_train_pairwise.jsonl")

    ap.add_argument("--cand_topk", type=int, default=120, help="TopK candidates from graph to mine hard negatives.")
    ap.add_argument("--topM", type=int, default=80)

    ap.add_argument("--hard_negs", type=int, default=6)
    ap.add_argument("--rand_negs", type=int, default=2)
    ap.add_argument("--max_pos_per_query", type=int, default=20)

    # tool text template knobs (MUST match inference settings)
    ap.add_argument("--tool_text_max_feats", type=int, default=20)
    ap.add_argument("--tool_text_max_co", type=int, default=10)
    ap.add_argument("--tool_text_max_sim", type=int, default=10)

    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    g = json.loads(Path(args.graph).read_text(encoding="utf-8"))
    gi = GraphIndex(g)

    # docid -> tool_id
    docid2tid: Dict[int, str] = {}
    for n in gi.tools:
        try:
            docid2tid[int(n["docid"])] = n["id"]
        except Exception:
            continue

    qids, queries = load_queries_tsv(args.query_path)
    qrels = load_qrels(args.qrels_path)  # qid -> set(docid)

    value_index = build_value_index(gi)
    all_tool_ids: List[str] = [t["id"] for t in gi.tools]

    outp = Path(args.out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_queries_used = 0

    with outp.open("w", encoding="utf-8") as f:
        for qid, q in zip(qids, queries):
            pos_docids = list(qrels.get(int(qid), set()))
            if not pos_docids:
                continue

            # map docid -> tool_id
            pos_tool_ids = []
            for d in pos_docids:
                if d in docid2tid:
                    pos_tool_ids.append(docid2tid[d])
            if not pos_tool_ids:
                continue

            # cap positives per query (avoid very long tails)
            pos_tool_ids = pos_tool_ids[: args.max_pos_per_query]
            pos_set = set(pos_tool_ids)

            # graph candidates for hard negatives
            seeds = rule_match_seeds(q, value_index, max_hits=40)
            ranked_tools, _ = graph_spread_and_rank(
                gi,
                q,
                seeds,
                topK=args.cand_topk,
                topM=args.topM,
                max_triples=0,
            )
            cand_tool_ids = [tid for tid, _ in ranked_tools]

            hard_pool = [tid for tid in cand_tool_ids if tid not in pos_set]
            rand_pool = [tid for tid in all_tool_ids if tid not in pos_set]
            if not rand_pool:
                continue

            # prebuild texts to reduce repeated work
            tool_text_cache = {}

            def get_text(tid: str) -> str:
                if tid not in tool_text_cache:
                    tool_text_cache[tid] = build_tool_text(
                        gi,
                        tid,
                        max_feats=args.tool_text_max_feats,
                        max_co=args.tool_text_max_co,
                        max_sim=args.tool_text_max_sim,
                    )
                return tool_text_cache[tid]

            wrote_for_this_query = 0
            for pos_tid in pos_tool_ids:
                if not hard_pool and args.rand_negs <= 0:
                    continue

                # hard negatives: take top-ranked non-relevant tools
                hard_negs = hard_pool[: max(0, args.hard_negs)]

                # random negatives
                k = min(args.rand_negs, len(rand_pool))
                rand_negs = random.sample(rand_pool, k=k) if k > 0 else []

                pos_text = get_text(pos_tid)

                for neg_tid in hard_negs:
                    neg_text = get_text(neg_tid)
                    obj = {
                        "qid": int(qid),
                        "query": q,
                        "pos_tool_id": pos_tid,
                        "neg_tool_id": neg_tid,
                        "pos_text": pos_text,
                        "neg_text": neg_text,
                        "neg_type": "hard",
                    }
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    n_written += 1
                    wrote_for_this_query += 1

                for neg_tid in rand_negs:
                    neg_text = get_text(neg_tid)
                    obj = {
                        "qid": int(qid),
                        "query": q,
                        "pos_tool_id": pos_tid,
                        "neg_tool_id": neg_tid,
                        "pos_text": pos_text,
                        "neg_text": neg_text,
                        "neg_type": "random",
                    }
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    n_written += 1
                    wrote_for_this_query += 1

            if wrote_for_this_query > 0:
                n_queries_used += 1

    print("saved:", outp)
    print("queries_used:", n_queries_used)
    print("num_examples:", n_written)


if __name__ == "__main__":
    main()
