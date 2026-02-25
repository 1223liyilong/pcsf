# -*- coding: utf-8 -*-
"""
Evaluation-only for keyword_spread outputs.

Usage:
  python eval_keyword_spread.py --outputs runs/keyword_spread/test_outputs.jsonl --qrels qrels.test.txt
"""
import argparse, json
from pathlib import Path
import numpy as np

def dcg_at_k(labels_sorted, k: int) -> float:
    k=min(k, len(labels_sorted))
    if k<=0: return 0.0
    gains=np.asarray(labels_sorted[:k], dtype=np.float32)
    discounts=1.0/np.log2(np.arange(2, k+2))
    return float((gains*discounts).sum())

def ndcg_at_k(labels_sorted, k: int) -> float:
    dcg=dcg_at_k(labels_sorted,k)
    ideal=np.sort(np.asarray(labels_sorted[:k], dtype=np.int32))[::-1]
    idcg=dcg_at_k(ideal,k)
    return dcg/idcg if idcg>0 else 0.0

def ap_at_k(labels_sorted, k: int, num_pos: int) -> float:
    k=min(k, len(labels_sorted))
    if k<=0 or num_pos<=0: return 0.0
    rel=np.asarray(labels_sorted[:k], dtype=np.float32)
    if rel.sum()==0: return 0.0
    cumsum=np.cumsum(rel)
    prec=cumsum/np.arange(1,k+1)
    return float((prec*rel).sum()/num_pos)

def hit_at_k(labels_sorted, k: int) -> float:
    k=min(k, len(labels_sorted))
    return 1.0 if sum(labels_sorted[:k])>0 else 0.0

def recall_at_k(labels_sorted, k: int, num_pos: int) -> float:
    k=min(k, len(labels_sorted))
    if num_pos<=0: return 0.0
    return float(sum(labels_sorted[:k]) / num_pos)

def load_qrels(path: str):
    rel={}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            parts=line.split()
            qid=int(parts[0]); docid=int(parts[2])
            r=int(parts[3]) if len(parts)>3 else 1
            if r>0:
                rel.setdefault(qid, set()).add(docid)
    return rel

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--outputs", default="runs/keyword_spread/test_outputs.jsonl")
    ap.add_argument("--qrels", default="qrels.test.txt")
    ap.add_argument("--ks", default="1,3,5,10,30,100")
    args=ap.parse_args()

    ks=[int(x) for x in args.ks.split(",") if x.strip()]
    qrels=load_qrels(args.qrels)

    sums={f"ndcg@{k}":0.0 for k in ks}
    sums.update({f"recall@{k}":0.0 for k in ks})
    sums.update({f"map@{k}":0.0 for k in ks})
    sums.update({f"hit@{k}":0.0 for k in ks})
    n=0

    with open(args.outputs, "r", encoding="utf-8") as f:
        for line in f:
            obj=json.loads(line)
            qid=int(obj["qid"])
            preds=[int(x["docid"]) for x in obj["tools"]]
            gold=qrels.get(qid, set())
            num_pos=len(gold)
            labels=[1 if d in gold else 0 for d in preds[:max(ks)]]
            for k in ks:
                sums[f"ndcg@{k}"] += ndcg_at_k(labels, k)
                sums[f"recall@{k}"] += recall_at_k(labels, k, num_pos)
                sums[f"map@{k}"] += ap_at_k(labels, k, num_pos)
                sums[f"hit@{k}"] += hit_at_k(labels, k)
            n += 1

    if n==0: n=1
    metrics={k:v/n for k,v in sums.items()}
    show=[1,3,5]
    paper="  ".join([f"N@{k}={metrics[f'ndcg@{k}']*100:.2f}" for k in show] + [f"R@{k}={metrics[f'recall@{k}']*100:.2f}" for k in show])
    mono ="  ".join([f"MAP@{k}={metrics[f'map@{k}']*100:.2f}" for k in show] + [f"Hit@{k}={metrics[f'hit@{k}']*100:.2f}" for k in show])
    print("Paper-style (x100):", paper)
    print("Monotonic   (x100):", mono)
    Path("runs/keyword_spread").mkdir(parents=True, exist_ok=True)
    Path("runs/keyword_spread/metrics_eval_only.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__=="__main__":
    main()
