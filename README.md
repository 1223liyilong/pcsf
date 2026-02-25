# 子图检索：关键词 -> 图发散 -> 三元组排序（可选 Reranker）

这套代码实现“显式子图检索”：
- 从 query 抽取/匹配 feature 种子节点
- 在全局图上做两跳发散（feature->tool, tool->tool）
- 生成并排序三元组（triple ranking）
- 聚合得到 TopK 工具，并导出**可解释子图** + **可喂给 LLM 的紧凑 prompt**

## 文件
- `global_graph.json`：原始全局图
- `global_graph_aug.json`：增强图（新增 TOOL_SIM / FEAT_SIM 边）
- `build_augmented_graph.py`：从原图构建增强图
- `precompute_embeddings.py`：用预训练 embedding 模型预计算 feature 向量（可选）
- `subgraph_keyword_spread.py`：主检索脚本（输出 jsonl + 可选指标）
- `eval_keyword_spread.py`：只评测脚本

## 1) 构建增强图（可选，但推荐）
```bash
python build_augmented_graph.py --in_graph global_graph.json --out_graph global_graph_aug.json
```

## 2) 仅用规则 + 图发散（不需要任何预训练模型）
```bash
python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt --qrels_path qrels.test.txt
```

## 2.5) 新增：预算约束的“连通子图最优化”（Steiner forest / PCSF 近似）
默认实现会先生成候选 triples，然后用一个无依赖的贪心 PCSF 近似算法选择一个
**更紧凑、尽量连通、且预算可控**的解释子图（可替代粗暴的 top-K triples）。

```bash
python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt --qrels_path qrels.test.txt \
  --use_pcsf --pcsf_max_edges 120 --pcsf_edge_cost 0.10 --pcsf_split_penalty 0.25
```

常用调参：
- `--pcsf_max_edges`: 硬预算（相当于 max K）；
- `--pcsf_edge_cost` (lambda): 越大子图越小；
- `--pcsf_split_penalty` (mu): 越大越偏好“少分量/更连通”；
- `--pcsf_terminal_bonus`: 可选，鼓励覆盖更多 query 种子节点（多 topic）。

输出：
- `runs/keyword_spread/test_outputs.jsonl`（每条含 tools/evidence/related_tools/retrieved_subgraph/llm_prompt）
- `runs/keyword_spread/metrics.json`（如果提供 qrels）

## 2.6) （可选）结构化训练一个“边打分器”，让 PCSF 的 prize 来自可学习模型
上面的 PCSF 默认使用 `score_final` 作为边的 prize（来自图分数/可选 reranker 融合）。
如果你希望把“预算约束 + 连通优化”也写进训练目标（solver-in-the-loop structured loss），可以训练一个轻量的 **EdgeScorer**，让检索阶段的 PCSF 直接使用模型输出的 prize。

### 2.6.1 训练（structured loss + 辅助 BCE）
```bash
python train_edge_scorer_structured.py \
  --graph global_graph_aug.json \
  --train_query_path train.query.txt \
  --qrels_path qrels.train.tsv \
  --out_dir checkpoints/edge_scorer_struct \
  --pcsf_max_edges 120 --pcsf_edge_cost 0.10 --pcsf_split_penalty 0.25
```
产物会保存在 `checkpoints/edge_scorer_struct/edge_scorer_ep*.pt`。

> 说明：该训练脚本不依赖 transformers；只需要 PyTorch。

### 2.6.2 推理时启用训练好的 EdgeScorer（影响 PCSF 选边）
```bash
python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt --qrels_path qrels.test.txt \
  --use_pcsf \
  --edge_scorer_ckpt checkpoints/edge_scorer_struct/edge_scorer_ep3.pt \
  --edge_scorer_beta 1.0 \
  --pcsf_max_edges 120 --pcsf_edge_cost 0.10 --pcsf_split_penalty 0.25
```
其中 `--edge_scorer_beta` 控制“原有 score_final”和“EdgeScorer prize”的混合比例：
- `0.0`：完全不用 EdgeScorer（退化为原始 score_final）
- `1.0`：完全用 EdgeScorer 输出作为 PCSF 的 prize

### 2.6.3 调参建议（非常常用）
- 先固定 `pcsf_max_edges`，调 `pcsf_edge_cost` 让平均选边数接近预算；
- 再调 `pcsf_split_penalty` 控制连通性：大→更连通，小→更允许多分量；
- `edge_scorer_beta` 建议从 `0.3~0.5` 开始，确认提升后再推到 `0.8~1.0`。

## 3) 加入“预训练 embedding 模型”做种子匹配（推荐）
### 3.1 先预计算 feature embeddings
```bash
python precompute_embeddings.py --graph global_graph_aug.json --model_name BAAI/bge-small-zh-v1.5
```

### 3.2 检索时启用 embedding seeds
```bash
python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt --qrels_path qrels.test.txt ^
  --embed_model_name BAAI/bge-small-zh-v1.5 --feature_emb_dir cache\embeddings
```

> 你也可以换成 `BAAI/bge-large-zh-v1.5` 或 `BAAI/bge-m3`（显存更大）。

## 4) 进一步：用 Cross-Encoder Reranker 给三元组重排（更强但更慢）
```bash
python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt --qrels_path qrels.test.txt ^
  --enable_reranker --reranker_model_name BAAI/bge-reranker-large
```

## Prompt 说明
默认对每个工具展示：
- 3 条匹配证据（feature）
- 6 条同簇/关联工具（CO_OCCUR/TOOL_SIM）
并且不输出权重、不输出内部 tool:xx id，保证信息密度同时可读。



备注：embedding 计算按 BGE 官方 Transformers 用法，取 `[CLS]` 向量并做 L2 归一化（更贴近 FlagEmbedding/官方示例）。

## 5) 新增：Reranker 直接重排“工具列表”（推荐）
> 之前的 `--enable_reranker` 只重排三元组，不会改变最终 tools 排名。
> 现在可以通过 `--rerank_target tools` 让 reranker 影响最终工具排序。

```bash
python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt --qrels_path qrels.test.txt ^
  --enable_reranker --reranker_model_name BAAI/bge-reranker-large --rerank_target tools
```

可选：同时重排 tools + triples（对“证据展示”也更友好）：
```bash
python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt --qrels_path qrels.test.txt ^
  --enable_reranker --reranker_model_name BAAI/bge-reranker-large --rerank_target both
```

## 6) 新增：微调你自己的 Tool Reranker（pairwise）
### 6.1 构造训练数据（hard negatives 来自图召回）
```bash
python build_reranker_data_pairwise.py --graph global_graph_aug.json --query_path train.query.txt --qrels_path qrels.train.tsv  --out_path cache/reranker_train_pairwise.jsonl --cand_topk 80 --hard_negs 6 --rand_negs 2
```

### 6.2 全参微调（最简单）
```bash
python train_reranker_pairwise.py --train_jsonl cache/reranker_train_pairwise.jsonl --base_model D:\bge-reranker-base --out_dir checkpoints/reranker_ft --epochs 4 --batch_size 16 --lr 1e-5 --fp16
```

python train_reranker_new.py --train_jsonl cache/reranker_train_pairwise.jsonl --base_model D:\bge-reranker-base --out_dir checkpoints\reranker_ft --epochs 4 --batch_size 16 --lr 1e-5 --fp16 --log_every 20 --eval_every 200 --save_every 1000 --num_workers 0

最新的用这个
python train_reranker_new1.py --base_model D:\bge-reranker-base  --train_jsonl cache\reranker_train_pairwise.jsonl --fp16_
python train_reranker_new.py --base_model D:\bge-reranker-base  --train_jsonl cache\reranker_train_pairwise.jsonl --fp16_

### 6.3 LoRA 微调（可选，省显存）
```bash
pip install -r requirements_lora.txt
python train_reranker_lora_pairwise.py --train_jsonl cache/reranker_train_pairwise.jsonl \
  --base_model BAAI/bge-reranker-base --out_dir checkpoints/reranker_lora \
  --epochs 1 --batch_size 32 --lr 2e-4 --fp16
```

### 6.4 用你训练好的 reranker 跑检索 + 评测
```bash
python subgraph_keyword_spread.py --graph global_graph_aug.json --query_path test.query.txt --qrels_path qrels.test.txt  --enable_reranker --reranker_model_name checkpoints/reranker_ft/ckpt_step_194000 --rerank_target tools

python eval_keyword_spread.py --outputs runs/keyword_spread/test_outputs.jsonl --qrels qrels.test.txt
```

### 输出里附带的 debug 分数
当 `--rerank_target tools` 时，每个工具会附带：
- `score_graph`：原图得分
- `score_graph_norm`：0..1 归一化后的图得分
- `score_rerank`：reranker 的 sigmoid 分数（0..1）
- `score`：最终混合分（也就是排序用的分）
