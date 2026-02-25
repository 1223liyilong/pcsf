# -*- coding: utf-8 -*-
"""Finetune a cross-encoder reranker with pairwise logistic loss.

Input JSONL should be produced by build_reranker_data_pairwise.py and contain:
  {query, pos_text, neg_text}

This script is intentionally minimal (Torch + Transformers). For lower VRAM,
use the LoRA version: train_reranker_lora_pairwise.py.

Example:
  python train_reranker_pairwise.py \
    --train_jsonl cache/reranker_train_pairwise.jsonl \
    --base_model BAAI/bge-reranker-base \
    --out_dir checkpoints/reranker_ft \
    --epochs 1 --batch_size 16 --lr 1e-5 --fp16
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup


class PairwiseJsonl(Dataset):
    def __init__(self, path: str):
        self.items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.items.append(json.loads(line))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _get_score(logits: torch.Tensor) -> torch.Tensor:
    # [B,1] or [B,2] ... unify to a single relevance score
    if logits.dim() == 2 and logits.size(-1) > 1:
        return logits[:, -1]
    return logits.squeeze(-1)


def _collate(batch, tok, max_len: int):
    q = [x["query"] for x in batch]
    pos = [x["pos_text"] for x in batch]
    neg = [x["neg_text"] for x in batch]
    pos_enc = tok(q, pos, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    neg_enc = tok(q, neg, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return pos_enc, neg_enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--base_model", default="BAAI/bge-reranker-base")
    ap.add_argument("--out_dir", default="checkpoints/reranker_ft")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model).to(device)

    ds = PairwiseJsonl(args.train_jsonl)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: _collate(b, tok, args.max_len),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = args.epochs * len(dl)
    warmup = int(total_steps * args.warmup_ratio)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=warmup, num_training_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=(args.fp16 and device.type == "cuda"))
    model.train()

    for ep in range(args.epochs):
        tot_loss = 0.0
        tot = 0
        for pos_enc, neg_enc in dl:
            for k in pos_enc:
                pos_enc[k] = pos_enc[k].to(device)
            for k in neg_enc:
                neg_enc[k] = neg_enc[k].to(device)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(args.fp16 and device.type == "cuda")):
                pos_out = model(**pos_enc)
                neg_out = model(**neg_enc)

                pos_s = _get_score(pos_out.logits)
                neg_s = _get_score(neg_out.logits)

                # pairwise logistic loss: log(1 + exp(-(pos-neg)))
                loss = F.softplus(-(pos_s - neg_s)).mean()

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            bs = pos_s.size(0)
            tot_loss += float(loss) * bs
            tot += bs

        print(f"epoch={ep+1} loss={tot_loss/max(1, tot):.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    print("saved model:", out_dir)


if __name__ == "__main__":
    main()
