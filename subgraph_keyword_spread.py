# -*- coding: utf-8 -*-
"""
Keyword -> Graph Spreading -> Triple Ranking (optional Reranker) -> Subgraph Retrieval

This implements an explicit, interpretable subgraph retrieval:
1) Seed features from query (rule match + optional embedding match)
2) Graph spreading:
   - Hop1: feature --ASSOC--> tool  (evidence triples)
   - Hop2: tool --CO_OCCUR/TOOL_SIM--> tool (related tool triples)
   - Optionally: feature --FEAT_SIM--> feature (expand seeds)
3) Triple ranking:
   - Graph score by design
   - Optional cross-encoder reranker score (BAAI/bge-reranker-large etc.)
4) Aggregate to tool ranking (TopK tools) and export:
   - compact LLM prompt (3 evidence per tool + 6 related tools)
   - JSONL with structured subgraph nodes/edges (for paper figures)

Inputs:
  global_graph_aug.json (or global_graph.json)
  test.query.txt  (qid<TAB>query)
  qrels.test.txt  (for eval, optional)

Outputs:
  runs/keyword_spread/test_outputs.jsonl
  runs/keyword_spread/metrics.json (if qrels provided)

Usage examples:
  # 1) Pure rule+graph (no LM needed)
  python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt

  # 2) Add embedding-based seed selection (requires precomputed feature embeddings)
  python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt \
    --embed_model_name D:\\bge-small-zh-v1.5 --feature_emb_dir cache\\embeddings

  # 3) Add cross-encoder reranker for triples (strong but slower)
  python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt \
    --reranker_model_name BAAI/bge-reranker-large --enable_reranker

Dependencies:
  pip install torch transformers numpy tqdm
"""
import os, json, argparse, math
from pathlib import Path
from typing import Dict, List, Tuple, Any, Set
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# transformers is optional: pure rule+graph mode should run without it.
try:
    from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
except Exception:  # pragma: no cover
    AutoTokenizer = None
    AutoModel = None
    AutoModelForSequenceClassification = None

# Optional: budget-aware connected subgraph selection
from pcsf_opt import solve_pcsf_greedy

# Optional: learned edge scorer (trained with structured objective)
from edge_scorer import EdgeScorer, triple_to_features

# -------------------- Utils --------------------
def log1p(x: float) -> float:
    return float(math.log(1.0 + max(0.0, x)))

def ndcg_at_k(labels_sorted: List[int], k: int) -> float:
    k=min(k, len(labels_sorted))
    if k<=0: return 0.0
    gains=np.array(labels_sorted[:k], dtype=np.float32)
    discounts=1.0/np.log2(np.arange(2, k+2))
    dcg=float((gains*discounts).sum())
    ideal=np.sort(gains)[::-1]
    idcg=float((ideal*discounts).sum())
    return (dcg/idcg) if idcg>0 else 0.0

def ap_at_k(labels_sorted: List[int], k: int, num_pos: int) -> float:
    k=min(k, len(labels_sorted))
    if k<=0 or num_pos<=0: return 0.0
    rel=np.array(labels_sorted[:k], dtype=np.float32)
    if rel.sum()==0: return 0.0
    cumsum=np.cumsum(rel)
    prec=cumsum/np.arange(1, k+1)
    return float((prec*rel).sum()/num_pos)

def hit_at_k(labels_sorted: List[int], k: int) -> float:
    k=min(k, len(labels_sorted))
    return 1.0 if sum(labels_sorted[:k])>0 else 0.0

def recall_at_k(labels_sorted: List[int], k: int, num_pos: int) -> float:
    k=min(k, len(labels_sorted))
    if num_pos<=0: return 0.0
    return float(sum(labels_sorted[:k]) / num_pos)

def load_queries_tsv(path: str) -> Tuple[List[int], List[str]]:
    qids=[]; qs=[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.rstrip("\n")
            if not line: continue
            qid, q = line.split("\t", 1)
            qids.append(int(qid)); qs.append(q)
    return qids, qs

def load_qrels(path: str) -> Dict[int, set]:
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

# -------------------- Graph Index --------------------
class GraphIndex:
    def __init__(self, graph: Dict[str,Any]):
        self.nodes = graph["nodes"]
        self.edges = graph["edges"]
        self.meta = graph.get("meta", {})

        self.node = {n["id"]: n for n in self.nodes}
        self.tools = [n for n in self.nodes if n.get("type")=="tool"]
        self.features = [n for n in self.nodes if n.get("type")=="feature"]
        self.domains = [n for n in self.nodes if n.get("type")=="domain"]

        # adjacency
        self.assoc_out = defaultdict(list)   # feat -> [(tool, w, c)]
        self.assoc_in  = defaultdict(list)   # tool -> [(feat, w, c)]
        self.cooccur   = defaultdict(list)   # tool -> [(tool2, w)]
        self.tool_sim  = defaultdict(list)   # tool -> [(tool2, sim)]
        self.feat_sim  = defaultdict(list)   # feat -> [(feat2, sim)]
        self.in_domain = {}                  # tool -> domain_id

        for e in self.edges:
            rel=e.get("rel")
            s=e.get("src"); d=e.get("dst")
            w=float(e.get("w", 0.0))
            c=int(e.get("c", 0)) if "c" in e else 0
            if rel=="ASSOC":
                self.assoc_out[s].append((d, w, c))
                self.assoc_in[d].append((s, w, c))
            elif rel=="CO_OCCUR":
                # treat as undirected
                self.cooccur[s].append((d, w))
                self.cooccur[d].append((s, w))
            elif rel=="TOOL_SIM":
                self.tool_sim[s].append((d, w))
                self.tool_sim[d].append((s, w))
            elif rel=="FEAT_SIM":
                self.feat_sim[s].append((d, w))
                self.feat_sim[d].append((s, w))
            elif rel=="IN_DOMAIN":
                self.in_domain[s]=d

    def tool_docid(self, tool_id: str) -> int:
        return int(self.node[tool_id].get("docid"))

    def tool_name(self, tool_id: str) -> str:
        return str(self.node[tool_id].get("name",""))

    def tool_domain(self, tool_id: str) -> str:
        return str(self.node[tool_id].get("domain",""))

    def feat_text(self, feat_id: str) -> str:
        n=self.node[feat_id]
        return f'{n.get("ftype","")}={n.get("value","")}'.strip("=")


# -------------------- Tool text for reranking/training --------------------
def build_tool_text(g: GraphIndex, tool_id: str,
                    max_feats: int = 20,
                    max_co: int = 10,
                    max_sim: int = 10) -> str:
    """Build a stable "doc-side" text for tool reranking / reranker finetuning.

    IMPORTANT: keep this template identical between training and inference.
    """
    name = g.tool_name(tool_id)
    domain = g.tool_domain(tool_id)

    feats = sorted(g.assoc_in.get(tool_id, []), key=lambda x: -x[1])[:max_feats]
    feat_str = "；".join([g.feat_text(fid) for fid, w, c in feats])

    co = sorted(g.cooccur.get(tool_id, []), key=lambda x: -x[1])[:max_co]
    co_str = "，".join([g.tool_name(t) for t, w in co])

    sim = sorted(g.tool_sim.get(tool_id, []), key=lambda x: -x[1])[:max_sim]
    sim_str = "，".join([g.tool_name(t) for t, s in sim])

    parts = [
        f"工具：{name}",
        f"领域：{domain}",
        f"关键特征：{feat_str}" if feat_str else "关键特征：无",
        f"常一起用：{co_str}" if co_str else "常一起用：无",
        f"相似工具：{sim_str}" if sim_str else "相似工具：无",
    ]
    return "\n".join(parts)

# -------------------- Seed selection --------------------
def build_value_index(g: GraphIndex) -> Dict[str, List[str]]:
    """
    Build a simple inverted index: feature value substring -> feature ids.
    We keep only values with length >=2 to reduce noise.
    """
    idx=defaultdict(list)
    for n in g.features:
        v=str(n.get("value","")).strip()
        if len(v) >= 2:
            idx[v].append(n["id"])
    return idx

def rule_match_seeds(query: str, value_index: Dict[str,List[str]], max_hits=30) -> Dict[str,float]:
    seeds={}
    # longest-first to reduce partial matches
    values=sorted(value_index.keys(), key=len, reverse=True)
    hits=0
    for v in values:
        if v in query:
            for fid in value_index[v]:
                seeds[fid]=max(seeds.get(fid, 0.0), 1.0)
            hits += 1
            if hits >= max_hits:
                break
    return seeds

@torch.no_grad()
def embed_texts(model, tok, texts: List[str], device, max_len=64, bs=64, fp16=False):
    embs=[]
    for i in range(0, len(texts), bs):
        batch=texts[i:i+bs]
        tb=tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        if fp16 and device.type=="cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out=model(**tb)
        else:
            out=model(**tb)
        h=out.last_hidden_state[:, 0]
        h=F.normalize(h, p=2, dim=-1)
        embs.append(h)
    return torch.cat(embs, dim=0)

def load_feature_emb(feature_emb_dir: str):
    d=Path(feature_emb_dir)
    ids=json.loads((d/"feature_ids.json").read_text(encoding="utf-8"))
    arr=np.load(d/"feature_emb.npy")
    return ids, arr

def embed_match_seeds_from_cache(query: str, feat_ids: List[str], feat_emb: np.ndarray,
                               tok, model, device, fp16: bool=False, topf: int=20, min_sim: float=0.25,
                               query_prefix: str="") -> Dict[str,float]:
    """
    Embedding-based seed selection (fast path): model/tok loaded once; feature_emb cached.
    """
    qtext=(query_prefix or "") + query
    q_emb = embed_texts(model, tok, [qtext], device, max_len=128, bs=1, fp16=fp16).cpu().numpy()[0]
    sims = feat_emb @ q_emb  # cosine
    topf=min(topf, sims.shape[0])
    idx = np.argpartition(-sims, topf)[:topf]
    idx = idx[np.argsort(-sims[idx])]

    seeds={}
    for j in idx:
        s=float(sims[j])
        if s < min_sim:
            continue
        seeds[feat_ids[j]] = max(seeds.get(feat_ids[j], 0.0), s)
    return seeds

# -------------------- Triple reranker (optional) --------------------
class TripleReranker:
    def __init__(self, model_name: str, device="auto", fp16=False):
        if AutoTokenizer is None or AutoModelForSequenceClassification is None:
            raise ImportError(
                "transformers is not installed. Install it to use --enable_reranker/--embed_model_name."
            )
        if device=="auto":
            device="cuda" if torch.cuda.is_available() else "cpu"
        self.device=torch.device(device)
        self.fp16=fp16 and self.device.type=="cuda"
        self.tok=AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score_pairs(self, queries: List[str], docs: List[str], max_len=512, bs=32) -> np.ndarray:
        assert len(queries)==len(docs)
        scores=[]
        for i in range(0, len(queries), bs):
            q=queries[i:i+bs]; d=docs[i:i+bs]
            batch=self.tok(q, d, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(self.device)
            if self.fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out=self.model(**batch)
            else:
                out=self.model(**batch)
            # usually shape [B,1] or [B,2]; take the last logit
            logit=out.logits
            if logit.dim()==2 and logit.size(-1)>1:
                s=logit[:, -1]
            else:
                s=logit.squeeze(-1)
            scores.append(s.float().cpu().numpy())
        return np.concatenate(scores, axis=0)

# -------------------- Core retrieval --------------------
def expand_feature_seeds(g: GraphIndex, seeds: Dict[str,float], max_new: int=10, sim_alpha: float=0.5) -> Dict[str,float]:
    """
    Optional: expand seeds along FEAT_SIM edges to cover near-miss features.
    """
    out=dict(seeds)
    # pick top seeds
    items=sorted(seeds.items(), key=lambda x: -x[1])[:max_new]
    for fid, w0 in items:
        for nb, sim in g.feat_sim.get(fid, [])[:5]:
            out[nb]=max(out.get(nb, 0.0), w0*sim_alpha*float(sim))
    return out

def graph_spread_and_rank(g: GraphIndex, query: str, seeds: Dict[str,float],
                          hop2_alpha: float=0.25, sim_alpha: float=0.15,
                          topM: int=80, topK: int=100, max_triples: int=800) -> Tuple[List[Tuple[str,float]], List[dict]]:
    """
    Returns:
      ranked_tools: [(tool_id, score)]
      triples: list of {src, rel, dst, score_graph, text}
    """
    tool_score=defaultdict(float)
    triples=[]

    # Hop1: evidence triples
    for fid, sw in seeds.items():
        for tid, w, c in g.assoc_out.get(fid, []):
            sc = float(sw) * log1p(w)
            if sc <= 0: 
                continue
            tool_score[tid] += sc
            triples.append({
                "src": fid, "rel": "ASSOC", "dst": tid,
                "score_graph": sc,
                "seed_w": float(sw),
                "edge_w": float(w),
                "text": f'证据：{g.feat_text(fid)} -> {g.tool_name(tid)}'
            })

    # Select topM tools from hop1
    top_tools = sorted(tool_score.items(), key=lambda x: -x[1])[:topM]

    # Hop2: related tools
    for tid, base_sc in top_tools:
        # CO_OCCUR
        for nb, w in g.cooccur.get(tid, [])[:50]:
            sc = float(base_sc) * hop2_alpha * log1p(w)
            if sc <= 0:
                continue
            tool_score[nb] += sc
            triples.append({
                "src": tid, "rel": "CO_OCCUR", "dst": nb,
                "score_graph": sc,
                "base_tool_sc": float(base_sc),
                "edge_w": float(w),
                "text": f'关联：{g.tool_name(tid)} <-> {g.tool_name(nb)}'
            })
        # TOOL_SIM
        for nb, sim in g.tool_sim.get(tid, [])[:50]:
            sc = float(base_sc) * sim_alpha * float(sim)
            if sc <= 0:
                continue
            tool_score[nb] += sc
            triples.append({
                "src": tid, "rel": "TOOL_SIM", "dst": nb,
                "score_graph": sc,
                "base_tool_sc": float(base_sc),
                "edge_w": float(sim),
                "text": f'相似：{g.tool_name(tid)} ~ {g.tool_name(nb)}'
            })

    ranked_tools = sorted(tool_score.items(), key=lambda x: -x[1])[:topK]

    # keep only top triples by graph score (speed)
    triples = sorted(triples, key=lambda x: -x["score_graph"])[:max_triples]
    return ranked_tools, triples

def rerank_triples(query: str, triples: List[dict], reranker: TripleReranker,
                   beta: float=0.5, top_for_rerank: int=300) -> List[dict]:
    if reranker is None or not triples:
        for t in triples:
            t["score_final"]=t["score_graph"]
        return triples

    top_for_rerank = min(top_for_rerank, len(triples))
    head = triples[:top_for_rerank]
    qlist=[query]*top_for_rerank
    dlist=[t["text"] for t in head]
    rs = reranker.score_pairs(qlist, dlist, max_len=256, bs=32)
    # normalize reranker scores to 0..1 (sigmoid)
    rs_sig = 1.0/(1.0+np.exp(-rs))
    for t, r in zip(head, rs_sig):
        t["score_rerank"]=float(r)
        t["score_final"]=float((1.0-beta)*t["score_graph"] + beta*t["score_rerank"])
    # tail
    for t in triples[top_for_rerank:]:
        t["score_final"]=t["score_graph"]
    triples = sorted(triples, key=lambda x: -x["score_final"])
    return triples


def rank_tools_from_triples(g: GraphIndex,
                           triples: List[dict],
                           topK: int = 100,
                           w_assoc: float = 1.0,
                           w_hop2: float = 0.6) -> List[Tuple[str, float]]:
    """Re-rank tools purely from the (possibly optimized) triple list.

    We intentionally keep this simple and *deterministic*:
    - ASSOC edges contribute strongly to the destination tool.
    - tool-tool edges contribute moderately to both ends.

    This ensures subgraph selection and tool ranking stay consistent.
    """
    tool_score = defaultdict(float)
    for t in triples:
        rel = t.get("rel")
        sc = float(t.get("score_final", t.get("score_graph", 0.0)))
        if sc <= 0:
            continue
        if rel == "ASSOC":
            dst = str(t.get("dst"))
            if g.node.get(dst, {}).get("type") == "tool":
                tool_score[dst] += w_assoc * sc
        elif rel in ("CO_OCCUR", "TOOL_SIM"):
            u = str(t.get("src"))
            v = str(t.get("dst"))
            if g.node.get(u, {}).get("type") == "tool":
                tool_score[u] += w_hop2 * sc
            if g.node.get(v, {}).get("type") == "tool":
                tool_score[v] += w_hop2 * sc
    ranked = sorted(tool_score.items(), key=lambda x: -x[1])[:int(topK)]
    return ranked


def pcsf_select_triples(
    triples: List[dict],
    *,
    terminals: Set[str],
    max_edges: int,
    base_cost: float,
    split_penalty_mu: float,
    rel_cost: Dict[str, float],
    terminal_bonus: float,
) -> Tuple[List[dict], Dict[str, float]]:
    """Select a compact, mostly-connected evidence subgraph via greedy PCSF."""
    if not triples:
        return triples, {"selected_edges": 0.0, "selected_components": 0.0}
    idxs, dbg = solve_pcsf_greedy(
        triples,
        prize_key="score_final",
        base_cost=base_cost,
        rel_cost=rel_cost,
        split_penalty_mu=split_penalty_mu,
        max_edges=max_edges,
        terminals=terminals,
        terminal_bonus=terminal_bonus,
    )
    idxset = set(idxs)
    out = [t for i, t in enumerate(triples) if i in idxset]
    # Keep a stable order: score_final desc
    out.sort(key=lambda x: -float(x.get("score_final", x.get("score_graph", 0.0))))
    return out, dbg



def _minmax_norm(xs: List[float]) -> List[float]:
    if not xs:
        return []
    mn, mx = float(min(xs)), float(max(xs))
    if mx - mn < 1e-8:
        return [0.5 for _ in xs]
    return [(float(x) - mn) / (mx - mn) for x in xs]

def rerank_tools(query: str,
                 ranked_tools: List[Tuple[str,float]],
                 g: GraphIndex,
                 reranker: TripleReranker,
                 beta: float = 0.5,
                 top_for_rerank: int = 50,
                 tool_text_max_feats: int = 20,
                 tool_text_max_co: int = 10,
                 tool_text_max_sim: int = 10) -> Tuple[List[Tuple[str,float]], Dict[str,dict]]:
    """Rerank tools with a cross-encoder.

    Returns:
      new_ranked_tools: [(tool_id, score_final)]
      debug: tool_id -> {score_graph, score_graph_norm, score_rerank, score_final}

    score_rerank is sigmoid(logit) in [0,1].
    score_graph is min-max normalized over the current candidate list.
    score_final = (1-beta)*graph_norm + beta*rerank
    """
    if not ranked_tools:
        return ranked_tools, {}

    graph_scores = [float(sc) for _, sc in ranked_tools]
    graph_norm = _minmax_norm(graph_scores)

    debug = {}
    if reranker is None:
        new = []
        for (tid, scg), gn in zip(ranked_tools, graph_norm):
            sf = float(gn)
            new.append((tid, sf))
            debug[tid] = {
                "score_graph": float(scg),
                "score_graph_norm": float(gn),
                "score_rerank": None,
                "score_final": float(sf),
            }
        new.sort(key=lambda x: -x[1])
        return new, debug

    n = min(int(top_for_rerank), len(ranked_tools))
    head = ranked_tools[:n]

    qlist = [query] * n
    dlist = [build_tool_text(g, tid,
                             max_feats=tool_text_max_feats,
                             max_co=tool_text_max_co,
                             max_sim=tool_text_max_sim)
             for tid, _ in head]

    logits = reranker.score_pairs(qlist, dlist, max_len=256, bs=32)
    rs = 1.0 / (1.0 + np.exp(-logits))  # sigmoid -> [0,1]

    new_sc = []
    for i, ((tid, scg), gn) in enumerate(zip(ranked_tools, graph_norm)):
        if i < n:
            rr = float(rs[i])
            sf = float((1.0 - beta) * float(gn) + beta * rr)
            debug[tid] = {
                "score_graph": float(scg),
                "score_graph_norm": float(gn),
                "score_rerank": float(rr),
                "score_final": float(sf),
            }
        else:
            sf = float(gn)
            debug[tid] = {
                "score_graph": float(scg),
                "score_graph_norm": float(gn),
                "score_rerank": None,
                "score_final": float(sf),
            }
        new_sc.append((tid, sf))

    new_sc.sort(key=lambda x: -x[1])
    return new_sc, debug



def rerank_tools(query: str,
                 ranked_tools: List[Tuple[str,float]],
                 g: GraphIndex,
                 reranker: TripleReranker,
                 beta: float=0.5,
                 top_for_rerank: int=50,
                 max_len: int=256,
                 bs: int=32,
                 tool_text_max_feats: int=20,
                 tool_text_max_co: int=10,
                 tool_text_max_sim: int=10) -> Tuple[List[Tuple[str,float]], Dict[str,dict]]:
    """Rerank tools (not triples).

    Returns:
      new_ranked_tools: [(tool_id, score_final)] sorted by score_final desc
      debug: tool_id -> {score_graph, score_graph_norm, score_rerank, score_final}

    score_rerank = sigmoid(logit) in [0,1]
    score_graph_norm = min-max of graph scores within the provided ranked_tools list
    score_final = (1-beta)*score_graph_norm + beta*score_rerank (for top_for_rerank)
                 else score_graph_norm
    """
    if (reranker is None) or (not ranked_tools):
        dbg={tid:{"score_graph":float(sc),"score_graph_norm":float(sc),"score_rerank":None,"score_final":float(sc)}
             for tid,sc in ranked_tools}
        return ranked_tools, dbg

    # normalize graph scores over current candidate list
    g_scores=[float(sc) for _, sc in ranked_tools]
    g_norm=_minmax_norm(g_scores)

    n=min(int(top_for_rerank), len(ranked_tools))
    head=ranked_tools[:n]

    qlist=[query]*n
    dlist=[build_tool_text(g, tid,
                          max_feats=tool_text_max_feats,
                          max_co=tool_text_max_co,
                          max_sim=tool_text_max_sim) for tid,_ in head]

    logits=reranker.score_pairs(qlist, dlist, max_len=max_len, bs=bs)
    rs=1.0/(1.0+np.exp(-logits))

    new=[]
    dbg={}
    for i,(tid, scg) in enumerate(ranked_tools):
        gn=float(g_norm[i])
        if i < n:
            rr=float(rs[i])
            sf=float((1.0-beta)*gn + beta*rr)
            dbg[tid]={"score_graph":float(scg),"score_graph_norm":gn,"score_rerank":rr,"score_final":sf}
        else:
            sf=gn
            dbg[tid]={"score_graph":float(scg),"score_graph_norm":gn,"score_rerank":None,"score_final":sf}
        new.append((tid, sf))

    new.sort(key=lambda x: -x[1])
    return new, dbg

def build_compact_llm_prompt(query: str, ranked_tools: List[Tuple[str,float]], triples: List[dict],
                             g: GraphIndex, per_tool_evidence=3, per_tool_related=6, top_show=10) -> Tuple[str, Dict[int, List[dict]], Dict[int, List[dict]], Dict[str,Any]]:
    """
    Returns:
      prompt, evidence_by_docid, related_by_docid, retrieved_subgraph_struct
    """
    # Build evidence map from ASSOC triples
    ev=defaultdict(list)
    relmap=defaultdict(list)

    for t in triples:
        if t["rel"]=="ASSOC":
            docid=g.tool_docid(t["dst"])
            ev[docid].append(t)
        elif t["rel"] in ("CO_OCCUR","TOOL_SIM"):
            docid=g.tool_docid(t["src"])
            relmap[docid].append(t)

    # select top tools to show
    show_tools = ranked_tools[:top_show]

    lines=[]
    lines.append("你是一个工具选择与推理助手。根据用户问题与下列候选工具证据，选择最合适的工具，并说明理由。")
    lines.append("")
    lines.append(f"用户问题：{query}")
    lines.append("")
    lines.append("候选工具（按相关性排序）：")

    sub_nodes=set()
    sub_edges=[]

    for rank, (tid, sc) in enumerate(show_tools, start=1):
        docid=g.tool_docid(tid)
        name=g.tool_name(tid)
        domain=g.tool_domain(tid)
        lines.append(f"{rank}. {name}（{domain}）")
        sub_nodes.add(tid)

        # evidence
        e_list = sorted(ev.get(docid, []), key=lambda x: -x.get("score_final", x["score_graph"]))[:per_tool_evidence]
        if e_list:
            lines.append("   - 匹配证据：")
            for e in e_list:
                feat=e["src"]
                ftxt=g.feat_text(feat)
                lines.append(f"     • {ftxt}")
                sub_nodes.add(feat)
                sub_edges.append({"src": feat, "rel":"ASSOC", "dst": tid})
        else:
            lines.append("   - 匹配证据：无")

        # related tools
        r_list = sorted(relmap.get(docid, []), key=lambda x: -x.get("score_final", x["score_graph"]))[:per_tool_related]
        if r_list:
            lines.append("   - 相关工具（同类/经常一起使用）：")
            seen=set()
            for r in r_list:
                nb = r["dst"]
                nb_docid=g.tool_docid(nb)
                if nb_docid in seen:
                    continue
                seen.add(nb_docid)
                lines.append(f"     • {g.tool_name(nb)}（{g.tool_domain(nb)}）")
                sub_nodes.add(nb)
                sub_edges.append({"src": tid, "rel": r["rel"], "dst": nb})
                if len(seen) >= per_tool_related:
                    break
        else:
            lines.append("   - 相关工具：无")
        lines.append("")

    lines.append("任务：")
    lines.append("1) 选择一个或多个最合适的工具；")
    lines.append("2) 用上面的“匹配证据”解释你的选择；")
    lines.append("3) 如果需要组合工具，说明组合顺序。")

    # Build evidence_by_docid in a clean format (no weights)
    evidence_by_docid={}
    for tid,_ in show_tools:
        docid=g.tool_docid(tid)
        e_list = sorted(ev.get(docid, []), key=lambda x: -x.get("score_final", x["score_graph"]))[:per_tool_evidence]
        evidence_by_docid[docid]=[{"feature": g.feat_text(e["src"])} for e in e_list]

    related_by_docid={}
    for tid,_ in show_tools:
        docid=g.tool_docid(tid)
        r_list = sorted(relmap.get(docid, []), key=lambda x: -x.get("score_final", x["score_graph"]))[:per_tool_related]
        out=[]
        seen=set()
        for r in r_list:
            nb=r["dst"]; nb_docid=g.tool_docid(nb)
            if nb_docid in seen: 
                continue
            seen.add(nb_docid)
            out.append({"tool": g.tool_name(nb), "domain": g.tool_domain(nb), "relation": r["rel"]})
            if len(out)>=per_tool_related:
                break
        related_by_docid[docid]=out

    # build subgraph struct
    node_list=[]
    for nid in sub_nodes:
        n=g.node[nid]
        if n.get("type")=="tool":
            node_list.append({"id": nid, "type":"tool", "docid": n.get("docid"), "name": n.get("name"), "domain": n.get("domain")})
        elif n.get("type")=="feature":
            node_list.append({"id": nid, "type":"feature", "ftype": n.get("ftype"), "value": n.get("value")})
        else:
            node_list.append({"id": nid, "type": n.get("type"), "value": n.get("value")})

    subgraph={"nodes": node_list, "edges": sub_edges}
    return "\n".join(lines), evidence_by_docid, related_by_docid, subgraph

def evaluate_outputs(outputs_path: str, qrels_path: str, ks=(1,3,5,10,20,30,100)) -> Dict[str,float]:
    qrels=load_qrels(qrels_path)
    sums={f"ndcg@{k}":0.0 for k in ks}
    sums.update({f"recall@{k}":0.0 for k in ks})
    sums.update({f"map@{k}":0.0 for k in ks})
    sums.update({f"hit@{k}":0.0 for k in ks})
    n=0
    with open(outputs_path, "r", encoding="utf-8") as f:
        for line in f:
            obj=json.loads(line)
            qid=int(obj["qid"])
            gold=qrels.get(qid, set())
            num_pos=len(gold)
            preds=[int(x["docid"]) for x in obj["tools"]]
            # binary labels list for maxK
            maxk=max(ks)
            labels=[1 if d in gold else 0 for d in preds[:maxk]]
            for k in ks:
                sums[f"ndcg@{k}"] += ndcg_at_k(labels, k)
                sums[f"recall@{k}"] += recall_at_k(labels, k, num_pos)
                sums[f"map@{k}"] += ap_at_k(labels, k, num_pos)
                sums[f"hit@{k}"] += hit_at_k(labels, k)
            n += 1
    if n==0: n=1
    return {k:v/n for k,v in sums.items()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--graph", default="global_graph_aug.json")
    ap.add_argument("--query_path", default="test.query.txt")
    ap.add_argument("--qrels_path", default="", help="Optional. If provided, compute metrics.")
    ap.add_argument("--out_dir", default=os.path.join("runs","keyword_spread"))
    ap.add_argument("--topK", type=int, default=100)
    ap.add_argument("--top_show", type=int, default=10)
    ap.add_argument("--topM", type=int, default=80)
    ap.add_argument("--max_triples", type=int, default=800)
    ap.add_argument("--hop2_alpha", type=float, default=0.25)
    ap.add_argument("--sim_alpha", type=float, default=0.15)
    ap.add_argument("--expand_feat", action="store_true", help="Expand seeds via FEAT_SIM edges.")
    ap.add_argument("--feat_expand_max", type=int, default=10)

    # Embedding seed selection (optional)
    ap.add_argument("--feature_emb_dir", default="", help="Directory produced by precompute_embeddings.py")
    ap.add_argument("--embed_model_name", default="", help="If set, use embedding match for seeds (requires feature_emb_dir).")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed_topf", type=int, default=20)
    ap.add_argument("--seed_min_sim", type=float, default=0.25)
    ap.add_argument("--query_prefix", default="", help="Optional instruction prefix for query embedding only.")

    # Triple reranker (optional)
    ap.add_argument("--enable_reranker", action="store_true")
    ap.add_argument("--reranker_model_name", default="BAAI/bge-reranker-large")
    ap.add_argument("--rerank_beta", type=float, default=0.5)
    ap.add_argument("--rerank_top", type=int, default=300)
    ap.add_argument("--rerank_target", default="triples", choices=["triples","tools","both"],
                    help="What to rerank: only triples (default), tools, or both.")

    # Learned edge scorer (optional, produced by train_edge_scorer_structured.py)
    ap.add_argument(
        "--edge_scorer_ckpt",
        default="",
        help="Path to an EdgeScorer checkpoint (.pt) to produce p_theta(e|q) for subgraph selection.",
    )
    ap.add_argument(
        "--edge_scorer_beta",
        type=float,
        default=1.0,
        help="Interpolate existing score_final with learned edge prize: new=(1-beta)*old + beta*edge_prize.",
    )
    # ap.add_argument("--tool_rerank_top", type=int, default=50,
    #                 help="Rerank only top-N tools from graph stage (<=topK).")
    # ap.add_argument("--tool_text_max_feats", type=int, default=20)
    # ap.add_argument("--tool_text_max_co", type=int, default=10)
    # ap.add_argument("--tool_text_max_sim", type=int, default=10)


    # Rerank target: triples / tools / both
    ap.add_argument("--tool_rerank_top", type=int, default=50, help="How many top tools to cross-encode rerank.")
    ap.add_argument("--tool_text_max_feats", type=int, default=20)
    ap.add_argument("--tool_text_max_co", type=int, default=10)
    ap.add_argument("--tool_text_max_sim", type=int, default=10)

    # prompt shaping
    ap.add_argument("--per_tool_evidence", type=int, default=3)
    ap.add_argument("--per_tool_related", type=int, default=6)

    # -------------------- PCSF / Steiner-forest selection (optional) --------------------
    ap.add_argument("--use_pcsf", action="store_true",
                    help="Use budget-aware connected subgraph selection (greedy PCSF) instead of raw top-triples.")
    ap.add_argument("--pcsf_max_edges", type=int, default=120,
                    help="Hard cap on number of selected triples/edges for the retrieved subgraph.")
    ap.add_argument("--pcsf_edge_cost", type=float, default=0.10,
                    help="Per-edge cost (lambda). Larger -> smaller subgraphs.")
    ap.add_argument("--pcsf_split_penalty", type=float, default=0.25,
                    help="Split penalty (mu). Larger -> prefer fewer connected components.")
    ap.add_argument("--pcsf_terminal_bonus", type=float, default=0.0,
                    help="Bonus prize when a selected edge newly covers a terminal(seed) node.")
    ap.add_argument("--pcsf_cost_assoc", type=float, default=1.0)
    ap.add_argument("--pcsf_cost_cooccur", type=float, default=1.15)
    ap.add_argument("--pcsf_cost_toolsim", type=float, default=1.15)
    ap.add_argument("--pcsf_cost_featsim", type=float, default=1.10)

    # Eval cutoffs (if qrels provided)
    ap.add_argument(
        "--eval_ks",
        default="1,3,5,10,20",
        help="Comma-separated cutoffs for metrics when --qrels_path is provided. Example: 1,3,5,10,20",
    )
    args=ap.parse_args()

    # Parse eval cutoffs early (used only when qrels_path is provided)
    try:
        eval_ks = [int(x.strip()) for x in str(args.eval_ks).split(",") if x.strip()]
        eval_ks = sorted(set([k for k in eval_ks if k > 0]))
        if not eval_ks:
            eval_ks = [1, 3, 5, 10, 20]
    except Exception:
        eval_ks = [1, 3, 5, 10, 20]

    g=json.loads(Path(args.graph).read_text(encoding="utf-8"))
    gi=GraphIndex(g)

    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path=out_dir/"test_outputs.jsonl"

    qids, queries = load_queries_tsv(args.query_path)
    value_index = build_value_index(gi)

    # Optional: embedding-based seed selection (load once)
    embed_tok = None
    embed_model = None
    feat_ids_cache = None
    feat_emb_cache = None
    if args.embed_model_name and args.feature_emb_dir and Path(args.feature_emb_dir).exists():
        if AutoTokenizer is None or AutoModel is None:
            raise ImportError(
                "transformers is not installed. Install it to use --embed_model_name (embedding seeds)."
            )
        feat_ids_cache, feat_emb_cache = load_feature_emb(args.feature_emb_dir)
        if args.device=="auto":
            args.device="cuda" if torch.cuda.is_available() else "cpu"
        embed_device = torch.device(args.device)
        embed_tok = AutoTokenizer.from_pretrained(args.embed_model_name, use_fast=True)
        embed_model = AutoModel.from_pretrained(args.embed_model_name).to(embed_device)
        embed_model.eval()

    reranker=None
    if args.enable_reranker:
        reranker=TripleReranker(args.reranker_model_name, device=args.device, fp16=args.fp16)

    # Optional: learned edge scorer (for p_theta(e|q))
    edge_scorer = None
    edge_device = None
    edge_fp16 = False
    if str(args.edge_scorer_ckpt).strip():
        # Resolve device independently (args.device might still be 'auto')
        if args.device == "auto":
            edge_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            edge_device = torch.device(str(args.device))
        edge_scorer = EdgeScorer().to(edge_device)
        ckpt = torch.load(str(args.edge_scorer_ckpt), map_location=edge_device)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        edge_scorer.load_state_dict(state, strict=True)
        edge_scorer.eval()
        if args.fp16 and edge_device.type == "cuda":
            edge_scorer.half()
            edge_fp16 = True

    with open(out_path, "w", encoding="utf-8") as f:
        for qid, q in tqdm(list(zip(qids, queries)), desc="retrieve"):
            # seeds: rule match
            seeds=rule_match_seeds(q, value_index, max_hits=40)

            # embedding match seeds (optional, uses cached feature embeddings and a single loaded encoder)
            if embed_model is not None and feat_ids_cache is not None and feat_emb_cache is not None:
                em_seeds = embed_match_seeds_from_cache(
                    q, feat_ids_cache, feat_emb_cache,
                    tok=embed_tok, model=embed_model, device=embed_device,
                    fp16=args.fp16,
                    topf=args.seed_topf, min_sim=args.seed_min_sim,
                    query_prefix=args.query_prefix
                )
                for fid, w in em_seeds.items():
                    seeds[fid]=max(seeds.get(fid, 0.0), float(w))

            if args.expand_feat:
                seeds = expand_feature_seeds(gi, seeds, max_new=args.feat_expand_max, sim_alpha=0.5)

            ranked_tools, triples = graph_spread_and_rank(
                gi, q, seeds,
                hop2_alpha=args.hop2_alpha,
                sim_alpha=args.sim_alpha,
                topM=args.topM,
                topK=args.topK,
                max_triples=args.max_triples
            )

            # 1) Ensure score_final exists (optionally via triple reranker)
            if args.enable_reranker and args.rerank_target in ("triples", "both"):
                triples = rerank_triples(q, triples, reranker, beta=args.rerank_beta, top_for_rerank=args.rerank_top)
            else:
                for t in triples:
                    t["score_final"] = t.get("score_graph", 0.0)

            # 1.5) Optional: override / blend with learned edge scorer prizes (aligned with structured training)
            if edge_scorer is not None and edge_device is not None and triples:
                # Batch compute p_theta(e|q) = softplus(EdgeScorer(feat(e,q)))
                dtype = torch.float16 if edge_fp16 else torch.float32
                feats = torch.tensor([triple_to_features(t) for t in triples], dtype=dtype, device=edge_device)
                with torch.no_grad():
                    logits = edge_scorer(feats).squeeze(-1)
                    prizes = edge_scorer.logits_to_prize(logits)
                prizes_cpu = prizes.float().cpu().tolist()
                beta = float(args.edge_scorer_beta)
                for t, pr in zip(triples, prizes_cpu):
                    t["score_edge"] = float(pr)
                    base = float(t.get("score_final", t.get("score_graph", 0.0)))
                    t["score_final"] = float((1.0 - beta) * base + beta * float(pr))

            # 2) Optional: PCSF selection to produce a compact, (mostly) connected evidence subgraph
            pcsf_debug = None
            if args.use_pcsf:
                rel_cost = {
                    "ASSOC": float(args.pcsf_cost_assoc),
                    "CO_OCCUR": float(args.pcsf_cost_cooccur),
                    "TOOL_SIM": float(args.pcsf_cost_toolsim),
                    "FEAT_SIM": float(args.pcsf_cost_featsim),
                }
                terminals = set(seeds.keys())
                triples, pcsf_debug = pcsf_select_triples(
                    triples,
                    terminals=terminals,
                    max_edges=int(args.pcsf_max_edges),
                    base_cost=float(args.pcsf_edge_cost),
                    split_penalty_mu=float(args.pcsf_split_penalty),
                    rel_cost=rel_cost,
                    terminal_bonus=float(args.pcsf_terminal_bonus),
                )

                # Recompute tool ranking from the selected triples so ranking & subgraph are consistent
                ranked_tools = rank_tools_from_triples(gi, triples, topK=args.topK)
                if not ranked_tools:
                    # fallback to original (rare: if no triples selected)
                    ranked_tools = graph_spread_and_rank(
                        gi, q, seeds,
                        hop2_alpha=args.hop2_alpha,
                        sim_alpha=args.sim_alpha,
                        topM=args.topM,
                        topK=args.topK,
                        max_triples=args.max_triples,
                    )[0]

            # 3) Optional: tool rerank (cross-encoder), after subgraph is finalized
            tool_debug = None
            if args.enable_reranker and args.rerank_target in ("tools", "both"):
                ranked_tools, tool_debug = rerank_tools(
                    q, ranked_tools, gi, reranker,
                    beta=args.rerank_beta,
                    top_for_rerank=args.tool_rerank_top,
                    tool_text_max_feats=args.tool_text_max_feats,
                    tool_text_max_co=args.tool_text_max_co,
                    tool_text_max_sim=args.tool_text_max_sim,
                )

            # build prompt + evidence
            prompt, evidence_by_docid, related_by_docid, subgraph = build_compact_llm_prompt(
                q, ranked_tools, triples, gi,
                per_tool_evidence=args.per_tool_evidence,
                per_tool_related=args.per_tool_related,
                top_show=args.top_show
            )

            tools_out=[]
            for tid, sc in ranked_tools:
                item={
                    "docid": gi.tool_docid(tid),
                    "name": gi.tool_name(tid),
                    "domain": gi.tool_domain(tid),
                    "score": float(sc)
                }
                if tool_debug is not None and tid in tool_debug:
                    # attach debug scores for analysis
                    item.update({k: v for k, v in tool_debug[tid].items() if k != "score_final"})
                tools_out.append(item)

            obj={
                "qid": int(qid),
                "query": q,
                "tools": tools_out,
                "evidence": evidence_by_docid,
                "related_tools": related_by_docid,
                "retrieved_subgraph": subgraph,
                "pcsf_debug": pcsf_debug,
                "llm_prompt": prompt
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print("Saved outputs:", out_path)

    if args.qrels_path and os.path.exists(args.qrels_path):
        # Make sure we have enough retrieved tools to evaluate up to max K.
        if args.topK < max(eval_ks):
            print(f"[warn] --topK={args.topK} < max(eval_ks)={max(eval_ks)}. Consider setting --topK >= {max(eval_ks)}.")
        metrics = evaluate_outputs(str(out_path), args.qrels_path, ks=tuple(eval_ks))
        show = eval_ks
        paper = "  ".join(
            [f"N@{k}={metrics[f'ndcg@{k}']*100:.2f}" for k in show]
            + [f"R@{k}={metrics[f'recall@{k}']*100:.2f}" for k in show]
        )
        mono = "  ".join(
            [f"MAP@{k}={metrics[f'map@{k}']*100:.2f}" for k in show]
            + [f"Hit@{k}={metrics[f'hit@{k}']*100:.2f}" for k in show]
        )
        print("Paper-style (x100):", paper)
        print("Monotonic   (x100):", mono)
        (out_dir/"metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Saved metrics:", out_dir/"metrics.json")

if __name__=="__main__":
    main()
