# -*- coding: utf-8 -*-
"""Pairwise fine-tuning script for a cross-encoder reranker.

Windows-friendly features:
- Logs *every* optimization step to CSV (loss/lr/etc.) for later plotting.
- Avoids common Windows multiprocessing issues by defaulting to num_workers=0.

Input JSONL format (one sample per line):
  {"query": "...", "pos_text": "...", "neg_text": "..."}

Outputs:
- Model directory under --out_dir (HuggingFace save_pretrained layout).
- Per-step training CSV at --log_csv.
- Optional quick-eval CSV at --eval_csv (writes only at eval steps).

Example (PowerShell):
  $env:PYTHONUNBUFFERED='1'
  python -u train_reranker_new.py --train_jsonl cache\reranker_train_pairwise.jsonl --fp16
"""

import argparse
import csv
import json
import os
import random
import time
import sys
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_score(logits: torch.Tensor) -> torch.Tensor:
    """Return a 1D relevance score from logits."""
    if logits.dim() == 2 and logits.size(-1) > 1:
        return logits[:, -1]
    return logits.squeeze(-1)


def collate_pairwise(batch, tok, max_len: int):
    q = [x["query"] for x in batch]
    pos = [x["pos_text"] for x in batch]
    neg = [x["neg_text"] for x in batch]
    pos_enc = tok(q, pos, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    neg_enc = tok(q, neg, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return pos_enc, neg_enc


class PairwiseCollator:
    """Top-level collator class (picklable on Windows)."""

    def __init__(self, tok, max_len: int):
        self.tok = tok
        self.max_len = max_len

    def __call__(self, batch):
        return collate_pairwise(batch, self.tok, self.max_len)


@torch.no_grad()
def quick_eval(model, dl, device, fp16: bool = False, max_batches: int = 50):
    """Sanity check: fraction where score(pos) > score(neg), and mean margin."""
    model.eval()
    correct = 0
    total = 0
    margins = []

    for i, (pos_enc, neg_enc) in enumerate(dl):
        if i >= max_batches:
            break

        for k in pos_enc:
            pos_enc[k] = pos_enc[k].to(device)
        for k in neg_enc:
            neg_enc[k] = neg_enc[k].to(device)

        with torch.cuda.amp.autocast(enabled=(fp16 and device.type == "cuda")):
            pos_out = model(**pos_enc)
            neg_out = model(**neg_enc)
            pos_s = get_score(pos_out.logits)
            neg_s = get_score(neg_out.logits)

        m = (pos_s - neg_s)
        correct += int((m > 0).sum().item())
        total += int(m.numel())
        margins.append(float(m.mean().item()))

    model.train()
    acc = correct / max(1, total)
    margin = sum(margins) / max(1, len(margins))
    return acc, margin


def _safe_load_tokenizer(model_name: str):
    try:
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception as e:
        print(f"[tok] use_fast=True failed ({type(e).__name__}: {e}); retry use_fast=False", flush=True)
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def _init_csv(path: str, fieldnames):
    # newline='' is important on Windows to avoid blank lines in CSV.
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    file_exists = os.path.exists(path)
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    if not file_exists:
        w.writeheader()
        f.flush()
    return f, w


def _parse_ks(ks_str: str):
    try:
        ks = [int(x.strip()) for x in str(ks_str).split(',') if x.strip()]
        ks = sorted(set([k for k in ks if k > 0]))
        return ks if ks else [1, 3, 5, 10, 20]
    except Exception:
        return [1, 3, 5, 10, 20]


def _run_subgraph_eval(
    *,
    subgraph_script: str,
    graph: str,
    query_path: str,
    qrels_path: str,
    out_dir: str,
    ckpt_dir: str,
    eval_ks: str,
    topK: int,
    rerank_target: str,
    rerank_beta: float,
    rerank_top: int,
    device: str,
    fp16: bool,
):
    """Run subgraph_keyword_spread.py as a subprocess and return parsed metrics.json.

    This keeps evaluation *identical* to your real pipeline (graph retrieval + optional tool rerank).
    """
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    maxk = max(_parse_ks(eval_ks))
    eff_topK = int(max(topK, maxk))

    cmd = [
        sys.executable,
        subgraph_script,
        '--graph', graph,
        '--query_path', query_path,
        '--qrels_path', qrels_path,
        '--out_dir', str(out_dir_p),
        '--topK', str(eff_topK),
        '--enable_reranker',
        '--reranker_model_name', ckpt_dir,
        '--rerank_target', rerank_target,
        '--rerank_beta', str(rerank_beta),
        '--rerank_top', str(rerank_top),
        '--eval_ks', str(eval_ks),
        '--device', str(device),
    ]
    if fp16:
        cmd.append('--fp16')

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            'subgraph eval failed (returncode=%s)\nSTDOUT:\n%s\nSTDERR:\n%s'
            % (r.returncode, r.stdout, r.stderr)
        )

    metrics_path = out_dir_p / 'metrics.json'
    if not metrics_path.exists():
        raise RuntimeError(f'metrics.json not found at: {metrics_path}. stdout:\n{r.stdout}')

    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    return metrics, r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--base_model", default="BAAI/bge-reranker-base")
    ap.add_argument("--out_dir", default="checkpoints/reranker_ft")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)

    # Progress / checkpoints
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--eval_batches", type=int, default=30)

    # DataLoader
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--allow_windows_workers", action="store_true",
                    help="Allow num_workers>0 on Windows (may be unstable/slow depending on tokenizer).")

    # Per-step logging
    ap.add_argument("--log_csv", default="logs/train_metrics.csv")
    ap.add_argument("--eval_csv", default="logs/eval_metrics.csv")
    ap.add_argument("--flush_every", type=int, default=50)

    # End-of-epoch test-set evaluation (graph retrieval + tool rerank)
    ap.add_argument('--test_graph', default='', help='Graph JSON used for test evaluation (same as subgraph_keyword_spread.py --graph).')
    ap.add_argument('--test_query_path', default='', help='Test queries file (same format as subgraph_keyword_spread.py --query_path).')
    ap.add_argument('--test_qrels_path', default='', help='Test qrels file (same as subgraph_keyword_spread.py --qrels_path).')
    ap.add_argument('--subgraph_script', default='subgraph_keyword_spread.py', help='Path to subgraph_keyword_spread.py for end-to-end evaluation.')
    ap.add_argument('--test_eval_ks', default='1,3,5,10,20', help='Comma-separated cutoffs for Hits@K / Recall@K logging.')
    ap.add_argument('--test_topK', type=int, default=100, help='How many candidate tools to keep before evaluation (must be >= max(test_eval_ks)).')
    ap.add_argument('--test_rerank_target', default='tools', choices=['triples','tools','both'], help='Rerank target passed to subgraph_keyword_spread.py.')
    ap.add_argument('--test_rerank_beta', type=float, default=0.5, help='rerank_beta passed to subgraph_keyword_spread.py.')
    ap.add_argument('--test_rerank_top', type=int, default=300, help='rerank_top passed to subgraph_keyword_spread.py.')
    ap.add_argument('--test_out_root', default=os.path.join('runs','epoch_test'), help='Root dir for per-epoch eval outputs (each epoch writes its own subdir).')
    ap.add_argument('--test_csv', default='logs/test_metrics.csv', help='CSV to log end-of-epoch Hits@K / Recall@K on test set.')

    args = ap.parse_args()

    test_enabled = bool(args.test_graph and args.test_query_path and args.test_qrels_path)
    test_ks = _parse_ks(args.test_eval_ks)
    if test_enabled:
        print(f"[test] enabled: ks={test_ks} graph={args.test_graph} query={args.test_query_path} qrels={args.test_qrels_path}", flush=True)
    else:
        if any([args.test_graph, args.test_query_path, args.test_qrels_path]):
            print('[warn] test eval args are partially provided; skipping end-of-epoch test evaluation.', flush=True)

    set_seed(args.seed)

    device = torch.device(args.device)

    if os.name == "nt" and args.num_workers > 0 and not args.allow_windows_workers:
        print("[warn] Windows detected: forcing --num_workers=0 (pass --allow_windows_workers to override).", flush=True)
        args.num_workers = 0

    print(
        f"[init] device={device} fp16={args.fp16} batch_size={args.batch_size} max_len={args.max_len} "
        f"num_workers={args.num_workers} seed={args.seed}",
        flush=True,
    )

    tok = _safe_load_tokenizer(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model).to(device)

    ds = PairwiseJsonl(args.train_jsonl)

    # small eval subset (first 2000)
    eval_size = min(2000, len(ds))
    eval_ds = torch.utils.data.Subset(ds, list(range(eval_size)))

    collator = PairwiseCollator(tok, args.max_len)

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    eval_dl = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = args.epochs * len(dl)
    warmup = int(total_steps * args.warmup_ratio)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=warmup, num_training_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=(args.fp16 and device.type == "cuda"))
    model.train()

    print(f"[data] train_examples={len(ds)} steps_per_epoch={len(dl)} total_steps={total_steps} warmup={warmup}", flush=True)

    # CSV loggers
    train_fields = [
        "global_step",
        "epoch",
        "loss",
        "loss_ema",
        "lr",
        "samples_seen",
        "elapsed_sec",
    ]
    eval_fields = ["global_step", "epoch", "pos_gt_neg_acc", "mean_margin"]

    train_f, train_w = _init_csv(args.log_csv, train_fields)
    eval_f, eval_w = _init_csv(args.eval_csv, eval_fields)

    test_f = None
    test_w = None
    if test_enabled:
        test_fields = ['global_step','epoch'] + [f'hit@{k}' for k in test_ks] + [f'recall@{k}' for k in test_ks]
        test_f, test_w = _init_csv(args.test_csv, test_fields)


    global_step = 0
    loss_ema = None
    t0 = time.time()
    seen = 0

    try:
        for ep in range(args.epochs):
            pbar = tqdm(
                dl,
                desc=f"epoch {ep+1}/{args.epochs}",
                dynamic_ncols=True,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]",
            )

            for pos_enc, neg_enc in pbar:
                global_step += 1

                for k in pos_enc:
                    pos_enc[k] = pos_enc[k].to(device, non_blocking=True)
                for k in neg_enc:
                    neg_enc[k] = neg_enc[k].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)

                with torch.cuda.amp.autocast(enabled=(args.fp16 and device.type == "cuda")):
                    pos_out = model(**pos_enc)
                    neg_out = model(**neg_enc)
                    pos_s = get_score(pos_out.logits)
                    neg_s = get_score(neg_out.logits)
                    loss = F.softplus(-(pos_s - neg_s)).mean()

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()

                bs = int(pos_s.size(0))
                seen += bs

                lval = float(loss.item())
                loss_ema = lval if loss_ema is None else (0.95 * loss_ema + 0.05 * lval)
                lr = float(sched.get_last_lr()[0])
                elapsed = float(time.time() - t0)

                # per-step CSV logging
                train_w.writerow(
                    {
                        "global_step": global_step,
                        "epoch": ep + 1,
                        "loss": lval,
                        "loss_ema": float(loss_ema),
                        "lr": lr,
                        "samples_seen": seen,
                        "elapsed_sec": elapsed,
                    }
                )
                if global_step % args.flush_every == 0:
                    train_f.flush()

                pbar.set_postfix({"loss": f"{loss_ema:.4f}", "lr": f"{lr:.2e}"})

                if global_step % args.log_every == 0:
                    dt = max(1e-6, elapsed)
                    sps = seen / dt
                    mem = ""
                    if device.type == "cuda":
                        mem_mb = torch.cuda.max_memory_allocated() / (1024**2)
                        mem = f" | max_mem={mem_mb:.0f}MB"
                    print(
                        f"[step {global_step}/{total_steps}] loss_ema={loss_ema:.4f} lr={lr:.2e} sps={sps:.1f}{mem}",
                        flush=True,
                    )

                if args.eval_every > 0 and global_step % args.eval_every == 0:
                    acc, margin = quick_eval(model, eval_dl, device, fp16=args.fp16, max_batches=args.eval_batches)
                    print(f"[eval step {global_step}] pos>neg_acc={acc:.3f} mean_margin={margin:.4f}", flush=True)
                    eval_w.writerow(
                        {
                            "global_step": global_step,
                            "epoch": ep + 1,
                            "pos_gt_neg_acc": acc,
                            "mean_margin": margin,
                        }
                    )
                    eval_f.flush()

                if args.save_every > 0 and global_step % args.save_every == 0:
                    ckpt = Path(args.out_dir) / f"ckpt_step_{global_step}"
                    ckpt.mkdir(parents=True, exist_ok=True)
                    tok.save_pretrained(ckpt)
                    model.save_pretrained(ckpt)
                    print(f"[save] {ckpt}", flush=True)

            print(f"[epoch_done] ep={ep+1} loss_ema={loss_ema:.4f}", flush=True)

            # End-of-epoch: run full pipeline eval on test set (optional)
            if test_enabled:
                # save epoch checkpoint for eval
                ckpt = Path(args.out_dir) / f'ckpt_epoch_{ep+1}'
                ckpt.mkdir(parents=True, exist_ok=True)
                tok.save_pretrained(ckpt)
                model.save_pretrained(ckpt)

                out_dir = Path(args.test_out_root) / f'epoch_{ep+1:03d}'
                try:
                    metrics, _stdout = _run_subgraph_eval(
                        subgraph_script=args.subgraph_script,
                        graph=args.test_graph,
                        query_path=args.test_query_path,
                        qrels_path=args.test_qrels_path,
                        out_dir=str(out_dir),
                        ckpt_dir=str(ckpt),
                        eval_ks=args.test_eval_ks,
                        topK=args.test_topK,
                        rerank_target=args.test_rerank_target,
                        rerank_beta=args.test_rerank_beta,
                        rerank_top=args.test_rerank_top,
                        device=args.device,
                        fp16=args.fp16,
                    )
                except Exception as e:
                    print(f'[test][error] {type(e).__name__}: {e}', flush=True)
                    raise

                # log Hits@K + Recall@K (x100 for readability)
                row = {'global_step': global_step, 'epoch': ep+1}
                parts = []
                for k in test_ks:
                    hv = float(metrics.get(f'hit@{k}', 0.0))
                    rv = float(metrics.get(f'recall@{k}', 0.0))
                    row[f'hit@{k}'] = hv * 100
                    row[f'recall@{k}'] = rv * 100
                    if k in (1,3,5,10):
                        parts.append(f'Hit@{k}={hv*100:.2f}')
                for k in test_ks:
                    rv = float(metrics.get(f'recall@{k}', 0.0))
                    if k in (1,3,5,10,20):
                        parts.append(f'R@{k}={rv*100:.2f}')

                if test_w is not None:
                    test_w.writerow(row)
                    test_f.flush()

                print('[test epoch %d] %s' % (ep+1, '  '.join(parts)), flush=True)


    finally:
        train_f.flush()
        train_f.close()
        eval_f.flush()
        eval_f.close()
        if test_f is not None:
            test_f.flush()
            test_f.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    print("[done] saved model:", out_dir, flush=True)
    print(f"[log] per-step CSV: {args.log_csv}", flush=True)
    print(f"[log] eval CSV: {args.eval_csv}", flush=True)


if __name__ == "__main__":
    main()
