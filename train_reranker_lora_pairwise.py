# -*- coding: utf-8 -*-
"""LoRA finetuning for a cross-encoder reranker with pairwise logistic loss.

Dependencies (install separately):
  pip install -r requirements_lora.txt

This is optional. If you don't want extra deps, use train_reranker_pairwise.py.

Example:
  python train_reranker_lora_pairwise.py \
    --train_jsonl cache/reranker_train_pairwise.jsonl \
    --base_model BAAI/bge-reranker-base \
    --out_dir checkpoints/reranker_lora \
    --epochs 1 --batch_size 32 --lr 2e-4 --fp16
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

try:
    from peft import LoraConfig, get_peft_model
except ImportError as e:
    raise SystemExit(
        "peft is not installed. Run: pip install -r requirements_lora.txt\n"
        f"Original error: {e}"
    )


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
    if logits.dim() == 2 and logits.size(-1) > 1:
        return logits[:, -1]
    return logits.squeeze(-1)


def _collate_fn(batch, tok, max_len):
    q = [x["query"] for x in batch]
    pos = [x["pos_text"] for x in batch]
    neg = [x["neg_text"] for x in batch]
    pos_enc = tok(q, pos, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    neg_enc = tok(q, neg, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return pos_enc, neg_enc


def _guess_lora_targets(model) -> list:
    """Heuristic: pick common attention projection layer names that exist."""
    candidates = ["query", "key", "value", "q_proj", "k_proj", "v_proj", "o_proj"]
    found = set()
    for name, _ in model.named_modules():
        for c in candidates:
            if name.endswith(c):
                found.add(c)
    # fall back to bert-style if nothing found
    if not found:
        found = {"query", "value"}
    return sorted(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--base_model", default="BAAI/bge-reranker-base")
    ap.add_argument("--out_dir", default="checkpoints/reranker_lora")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # LoRA config
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_targets", default="", help="Comma-separated target module suffixes. Default: auto-guess")

    args = ap.parse_args()

    device = torch.device(args.device)

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    base = AutoModelForSequenceClassification.from_pretrained(args.base_model)

    if args.lora_targets.strip():
        targets = [x.strip() for x in args.lora_targets.split(",") if x.strip()]
    else:
        targets = _guess_lora_targets(base)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=targets,
    )
    model = get_peft_model(base, lora_cfg).to(device)

    ds = PairwiseJsonl(args.train_jsonl)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: _collate_fn(b, tok, args.max_len),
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
            pos_enc = {k: v.to(device) for k, v in pos_enc.items()}
            neg_enc = {k: v.to(device) for k, v in neg_enc.items()}

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(args.fp16 and device.type == "cuda")):
                pos_out = model(**pos_enc)
                neg_out = model(**neg_enc)
                pos_s = _get_score(pos_out.logits)
                neg_s = _get_score(neg_out.logits)
                loss = F.softplus(-(pos_s - neg_s)).mean()

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            bs = pos_s.size(0)
            tot_loss += float(loss) * bs
            tot += bs

        print(f"epoch={ep+1} loss={tot_loss/max(1,tot):.4f}  lora_targets={targets}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    print("saved model:", out_dir)


if __name__ == "__main__":
    main()
