# CacheBlend-SSM Benchmark Design

> **Status**: Draft v1.0 — waiting for Experiment 1 results before finalizing.
> **Scope**: Full end-to-end benchmark aligned with CacheBlend paper §7, extended for SSM/Attention Hybrid architecture.

---

## 1. Objectives

1. Reproduce CacheBlend's "speed vs quality" baselines on standard RAG datasets.
2. Extend the benchmark to SSM/Attention Hybrid models (Zamba2 family).
3. Provide a reproducible evaluation pipeline for all downstream experiments.

---

## 2. Tasks & Input Templates

### 2.1 QA Tasks (Primary)

**Datasets**
- `2WikiMultihopQA` (`xanhho/2WikiMultihopQA`) — 167K train samples
- `Musique` (`bdsaglam/musique`) — 19.9K train samples

**Input construction**
1. Retrieve top-k relevant paragraphs (currently skipped; use all supporting + distracting paragraphs).
2. Split paragraphs into `max_tokens_per_chunk`-token chunks using tokenizer.
3. Concatenate chunks + question.

**Prompt template**
```
{chunk_1}

{chunk_2}
...

{chunk_K}

{question}
Answer within 5 words.
```

**Metrics**
- F1-score (word overlap)
- Exact Match (EM)

### 2.2 Summarization Tasks (Secondary)

**Datasets**
- `SAMSum` — dialogue summarization
- `MultiNews` — multi-document news summarization

**Prompt template** (few-shot if applicable)
```
Article: {text_1}
Summary: {summary_1}
...
Article: {text_K}
Summary:
```

**Metrics**
- ROUGE-L

### 2.3 Chunk Configuration

| Parameter | Main Experiment | Robustness Check |
|-----------|-----------------|------------------|
| Chunk length | 128 tokens | 256 tokens |
| Num chunks (K) | 4, 6, 8 | — |
| Total context | ~1K–4K tokens | — |

---

## 3. Models & Comparison Groups

### 3.1 Models

| Model | Architecture | Size | Notes |
|-------|-------------|------|-------|
| Zamba2-1.2B-instruct | SSM/Attention Hybrid | 1.2B | 38 layers, 6 attention layers at [5,11,17,23,29,35] |
| Qwen2.5-3B-Instruct | Pure Transformer | 3B | 36 layers, all attention |

### 3.2 Inference Strategies

| Strategy | Description | Quality Target |
|----------|-------------|----------------|
| **Full Recompute** | Standard prefill on entire input | Upper bound (baseline) |
| **Prefix Cache** | Reuse KV of first chunk only | Slightly below full recompute |
| **Full Reuse** | Concatenate per-chunk KV caches with RoPE shift | Fast but ignores cross-attention |
| **Selective Recompute** | Recompute KV for top-r% HKVD tokens (CacheBlend) | Near full recompute |
| **Hybrid-Selective** *(new)* | Selective recompute adapted for Hybrid (Exp 2+) | TBD |

### 3.3 Quality-Speed Trade-off Curves

For each strategy, sweep recompute ratio `r ∈ {5%, 10%, 15%, 20%}` and plot:
- TTFT vs F1/ROUGE-L
- Throughput (req/s) vs F1/ROUGE-L

---

## 4. Metrics (Aligned with CacheBlend §7)

### 4.1 Speed

- **TTFT** (Time-To-First-Token): wall-clock prefill latency
- **Prefill time**: per-layer breakdown (optional)
- **Throughput**: requests/sec or tokens/sec at saturation
- **GPU memory peak**: recorded via `torch.cuda.max_memory_allocated()`

### 4.2 Quality

- **F1-score**: for QA tasks (word-level overlap)
- **Exact Match (EM)**: for QA tasks
- **ROUGE-L**: for summarization tasks

### 4.3 Cache Statistics

- **Cache hit rate**: fraction of chunks with precomputed KV available
- **Average reused chunks**: per request
- **KV storage size**: GB per model / context length

---

## 5. Data Scale & Phases

| Phase | Samples | Purpose |
|-------|---------|---------|
| Smoke | 20 | Pipeline validation, quick CI |
| Pilot | 100 | Hyperparameter tuning, visualization |
| Report | 500 | Final comparison, main conclusions |

**Random seed**: `2026` (fixed across all phases).

---

## 6. Output Artifacts

Each run produces:

```
CacheBlendSSM/runs/<experiment_name>/
├── per_sample.json          # token-level details
├── summary.json             # mean/std/p25/p50/p75
├── report.md                # human-readable conclusions + chart paths
└── figures/
    ├── ttft_vs_quality.png
    ├── throughput_vs_quality.png
    └── cache_hit_rate.png
```

---

## 7. Environment & Reproducibility

- **Conda env**: `HiddenKV`
- **HF endpoint**: `HF_ENDPOINT=https://hf-mirror.com`
- **Dtype**: `bfloat16`
- **Device**: `cuda` (single GPU)
- **Batch size**: 1 (prefill-focused; batching in throughput experiments)

If OOM occurs:
1. Reduce `max_tokens_per_chunk`
2. Reduce `num_chunks`
3. Do **not** change metric definitions

---

## 8. Open Questions (To Be Resolved After Experiment 1)

1. **Selective recompute on Hybrid**: How to handle SSM states between attention layers? Options:
   - Recompute SSM states for selected tokens only (may not be possible due to sequential dependency)
   - Recompute all SSM states, only selective KV for attention layers
   - Use lightweight adapter to approximate SSM state correction

2. **Chunk retrieval pipeline**: Currently skipped. If full benchmark needs realistic retrieval:
   - Use `sentence-transformers/all-MiniLM-L6-v2` for embedding
   - Use FAISS or scikit-learn `NearestNeighbors` for top-k retrieval
   - This adds a preprocessing stage before benchmark runs

3. **Positional encoding for Zamba2**: Confirm RoPE base (`10000.0`) and ensure shift logic matches the model's internal implementation.

4. **SSM state caching**: Zamba2's mamba layers have `recurrent_states` and `conv_states`. Should these be cached and reused? If so, how to correct them when chunk position changes?

---

## 9. Timeline

| Step | Task | Depends On |
|------|------|-----------|
| 1 | Experiment 1: HKVD layer similarity | — |
| 2 | Resolve open questions 1 & 3 | Experiment 1 results |
| 3 | Implement Hybrid-Selective recompute prototype | Step 2 |
| 4 | Build full benchmark pipeline (retrieval + eval) | Step 3 |
| 5 | Pilot run (100 samples) | Step 4 |
| 6 | Report run (500 samples) + figure generation | Step 5 |
