# -*- coding: utf-8 -*-
"""
Precompute embeddings for feature nodes (and optionally tool nodes) using a pretrained embedding model.

Why:
- For seed selection: query -> top feature nodes by cosine similarity, to reduce reliance on exact string match.

Default embedding model:
- BAAI/bge-small-zh-v1.5 (or a local path)

Usage:
  python precompute_embeddings.py --graph global_graph_aug.json --model_name BAAI/bge-small-zh-v1.5
  python precompute_embeddings.py --graph global_graph_aug.json --model_name D:\bge-large-zh-v1.5 --fp16

Outputs (under --out_dir):
  feature_ids.json
  feature_emb.npy      (float32, L2-normalized)
  tool_ids.json        (optional, if --also_tools)
  tool_emb.npy         (optional)

Notes:
- If you use query_prefix during retrieval, you do NOT need it when embedding features (features are "doc side").
- For BGE v1.5, adding instruction is optional; test on your dataset.

Dependencies:
  pip install torch transformers numpy tqdm
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

def mean_pool(last_hidden, attention_mask):
    # For BGE (transformers usage), take [CLS] embedding
    return last_hidden[:, 0]

@torch.no_grad()
def encode_texts(model, tok, texts, device, max_len=64, bs=256, fp16=False):
    embs=[]
    for i in tqdm(range(0, len(texts), bs), desc="encode"):
        batch=texts[i:i+bs]
        tb=tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        if fp16:
            with torch.autocast(device_type="cuda" if device.type=="cuda" else "cpu", dtype=torch.float16):
                out=model(**tb)
        else:
            out=model(**tb)
        h=mean_pool(out.last_hidden_state, tb["attention_mask"])
        h=F.normalize(h, p=2, dim=-1)
        embs.append(h.cpu().numpy().astype("float32"))
    return np.concatenate(embs, axis=0)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--graph", default="global_graph_aug.json")
    ap.add_argument("--model_name", default="BAAI/bge-small-zh-v1.5")
    ap.add_argument("--out_dir", default=os.path.join("cache","embeddings"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--also_tools", action="store_true")
    args=ap.parse_args()

    if args.device=="auto":
        args.device="cuda" if torch.cuda.is_available() else "cpu"
    device=torch.device(args.device)

    g=json.loads(Path(args.graph).read_text(encoding="utf-8"))
    nodes=g["nodes"]

    feat_ids=[]; feat_text=[]
    tool_ids=[]; tool_text=[]

    for n in nodes:
        if n.get("type")=="feature":
            fid=n["id"]
            # compact feature text: ftype=value
            feat_ids.append(fid)
            feat_text.append(f'{n.get("ftype","") }={n.get("value","")}'.strip("="))
        elif n.get("type")=="tool":
            if args.also_tools:
                tool_ids.append(n["id"])
                tool_text.append(f'{n.get("name","")}；领域：{n.get("domain","")}')
    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    tok=AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model=AutoModel.from_pretrained(args.model_name).to(device)
    model.eval()

    feat_emb=encode_texts(model, tok, feat_text, device=device, max_len=32, bs=256, fp16=args.fp16)
    np.save(out_dir/"feature_emb.npy", feat_emb)
    (out_dir/"feature_ids.json").write_text(json.dumps(feat_ids, ensure_ascii=False), encoding="utf-8")
    (out_dir/"feature_shape.json").write_text(json.dumps({"n": int(feat_emb.shape[0]), "d": int(feat_emb.shape[1])}), encoding="utf-8")
    print("Saved feature embeddings:", out_dir)

    if args.also_tools:
        tool_emb=encode_texts(model, tok, tool_text, device=device, max_len=64, bs=128, fp16=args.fp16)
        np.save(out_dir/"tool_emb.npy", tool_emb)
        (out_dir/"tool_ids.json").write_text(json.dumps(tool_ids, ensure_ascii=False), encoding="utf-8")
        (out_dir/"tool_shape.json").write_text(json.dumps({"n": int(tool_emb.shape[0]), "d": int(tool_emb.shape[1])}), encoding="utf-8")
        print("Saved tool embeddings:", out_dir)

if __name__=="__main__":
    main()
