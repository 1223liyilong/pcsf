# -*- coding: utf-8 -*-
"""
Build an augmented heterogeneous graph for keyword->spread->triple-ranking subgraph retrieval.

Input:
  global_graph.json  (nodes + edges with rel in {ASSOC, CO_OCCUR, IN_DOMAIN})
Output:
  global_graph_aug.json (adds TOOL_SIM and FEAT_SIM edges)

TOOL_SIM:
  cosine similarity between tool feature-weight vectors (log1p(ASSOC_w))
FEAT_SIM:
  cosine similarity between feature tool-weight vectors (log1p(ASSOC_w))

This augmentation is optional but often helps graph spreading when CO_OCCUR is sparse.

Usage:
  python build_augmented_graph.py --in_graph global_graph.json --out_graph global_graph_aug.json
"""
import argparse, json, math
from pathlib import Path
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_graph", default="global_graph.json")
    ap.add_argument("--out_graph", default="global_graph_aug.json")
    ap.add_argument("--tool_topn", type=int, default=20)
    ap.add_argument("--tool_thresh", type=float, default=0.15)
    ap.add_argument("--feat_topn", type=int, default=5)
    ap.add_argument("--feat_thresh", type=float, default=0.20)
    args = ap.parse_args()

    g = json.loads(Path(args.in_graph).read_text(encoding="utf-8"))
    nodes, edges = g["nodes"], g["edges"]

    tool_ids = [n["id"] for n in nodes if n.get("type")=="tool"]
    feat_ids = [n["id"] for n in nodes if n.get("type")=="feature"]

    tool_index = {tid:i for i,tid in enumerate(tool_ids)}
    feat_index = {fid:i for i,fid in enumerate(feat_ids)}

    T, F = len(tool_ids), len(feat_ids)
    M = np.zeros((T,F), dtype=np.float32)

    for e in edges:
        if e.get("rel")=="ASSOC" and str(e.get("src","")).startswith("feat:") and str(e.get("dst","")).startswith("tool:"):
            ti = tool_index.get(e["dst"]); fi = feat_index.get(e["src"])
            if ti is None or fi is None: 
                continue
            M[ti, fi] = float(e.get("w", 0.0))

    M_log = np.log1p(M)
    M_norm = M_log / (np.linalg.norm(M_log, axis=1, keepdims=True) + 1e-9)
    tool_cos = M_norm @ M_norm.T

    tool_sim_edges=[]
    for i, tid in enumerate(tool_ids):
        sims = tool_cos[i].copy()
        sims[i] = -1.0
        topn = min(args.tool_topn, len(sims)-1)
        idx = np.argpartition(-sims, topn)[:topn]
        idx = idx[np.argsort(-sims[idx])]
        for j in idx:
            s=float(sims[j])
            if s < args.tool_thresh:
                continue
            if i < j:
                tool_sim_edges.append({"src": tid, "dst": tool_ids[j], "rel": "TOOL_SIM", "w": s})

    Fmat = M_log.T
    F_norm = Fmat / (np.linalg.norm(Fmat, axis=1, keepdims=True) + 1e-9)
    feat_cos = F_norm @ F_norm.T

    feat_sim_edges=[]
    for i, fid in enumerate(feat_ids):
        sims = feat_cos[i].copy()
        sims[i] = -1.0
        topn = min(args.feat_topn, len(sims)-1)
        idx = np.argpartition(-sims, topn)[:topn]
        idx = idx[np.argsort(-sims[idx])]
        for j in idx:
            s=float(sims[j])
            if s < args.feat_thresh:
                continue
            if i < j:
                feat_sim_edges.append({"src": fid, "dst": feat_ids[j], "rel": "FEAT_SIM", "w": s})

    out = {
        "nodes": nodes,
        "edges": edges + tool_sim_edges + feat_sim_edges,
        "meta": dict(g.get("meta", {}), augmented=True, added_edges={"TOOL_SIM": len(tool_sim_edges), "FEAT_SIM": len(feat_sim_edges)})
    }
    Path(args.out_graph).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("Saved:", args.out_graph)
    print("Added TOOL_SIM:", len(tool_sim_edges), "FEAT_SIM:", len(feat_sim_edges))

if __name__ == "__main__":
    main()
