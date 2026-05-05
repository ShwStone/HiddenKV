"""
Dataset utilities for CacheBlend-SSM experiments.
Loads 2WikiMultihopQA and Musique, constructs multi-chunk RAG-style inputs.
"""

import json
import os
import random
from typing import Any

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizer


def load_2wikimqa_df(split: str = "train") -> pd.DataFrame:
    """Load 2WikiMultihopQA from local HuggingFace cache."""
    path = hf_hub_download(
        repo_id="xanhho/2WikiMultihopQA",
        filename=f"{split}.parquet",
        repo_type="dataset",
    )
    return pd.read_parquet(path)


def load_musique_df(split: str = "train") -> pd.DataFrame:
    """Load Musique from local HuggingFace cache."""
    fname = f"musique_ans_v1.0_{split}.jsonl"
    path = hf_hub_download(
        repo_id="bdsaglam/musique",
        filename=fname,
        repo_type="dataset",
    )
    return pd.read_json(path, lines=True)


def parse_2wikimqa_context(raw: str) -> list[dict[str, Any]]:
    """Context is stored as a JSON string of [[title, text], ...].
    
    Note: text may be a list of sentence strings instead of a single string.
    We join with space when it's a list."""
    try:
        data = json.loads(raw)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            text = item[1]
            if isinstance(text, list):
                text = " ".join(str(s) for s in text)
            else:
                text = str(text)
            out.append({"title": str(item[0]), "text": text})
    return out


def parse_musique_paragraphs(paras: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize musique paragraph list."""
    out: list[dict[str, Any]] = []
    for p in paras:
        out.append(
            {
                "title": str(p.get("title", "")),
                "text": str(p.get("paragraph_text", p.get("text", ""))),
                "is_supporting": bool(p.get("is_supporting", False)),
            }
        )
    return out


def chunk_text(tokenizer: PreTrainedTokenizer, text: str, max_tokens: int) -> list[str]:
    """Split text into chunks of at most max_tokens tokens, without overlap."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks: list[str] = []
    for i in range(0, len(tokens), max_tokens):
        chunk_ids = tokens[i : i + max_tokens]
        chunks.append(tokenizer.decode(chunk_ids, skip_special_tokens=True))
    return chunks


def build_rag_input_tokens(
    tokenizer: PreTrainedTokenizer,
    chunks: list[str],
    question: str,
    answer_prompt: str = "\nAnswer within 5 words.",
    chunk_separator: str = "\n\n",
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Concatenate chunks + question into token IDs.

    Returns:
        chunk_token_ids: list of [1, L_i] tensors
        full_token_ids: [1, L_total] tensor
    """
    chunk_ids = [
        tokenizer(chunk, return_tensors="pt", add_special_tokens=False)["input_ids"]
        for chunk in chunks
    ]
    sep_ids = tokenizer(chunk_separator, return_tensors="pt", add_special_tokens=False)["input_ids"]
    q_ids = tokenizer(question, return_tensors="pt", add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(answer_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]

    parts = []
    for i, cid in enumerate(chunk_ids):
        parts.append(cid)
        if i < len(chunk_ids) - 1:
            parts.append(sep_ids)
    parts.extend([sep_ids, q_ids, prompt_ids])
    full_ids = torch.cat(parts, dim=1)
    
    # If tokenizer has chat_template, re-format full_ids via the template
    if getattr(tokenizer, "chat_template", None) is not None:
        context = chunk_separator.join(chunks)
        raw_text = f"{context}{chunk_separator}{question}{answer_prompt}"
        messages = [{"role": "user", "content": raw_text}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_ids = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"]
    
    return chunk_ids, full_ids


def build_rag_input(
    chunks: list[str],
    question: str,
    answer_prompt: str = "\nAnswer within 5 words.",
    chunk_separator: str = "\n\n",
    tokenizer: PreTrainedTokenizer | None = None,
) -> str:
    """Concatenate chunks + question into a single prompt string.
    
    If tokenizer is provided and has a chat_template, applies it for instruct models.
    """
    context = chunk_separator.join(chunks)
    raw_text = f"{context}{chunk_separator}{question}{answer_prompt}"
    if tokenizer is not None and getattr(tokenizer, "chat_template", None) is not None:
        messages = [{"role": "user", "content": raw_text}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return formatted
    return raw_text


def sample_rag_instances_from_2wikimqa(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizer,
    num_samples: int,
    max_tokens_per_chunk: int,
    num_chunks: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Sample RAG-style instances from 2WikiMultihopQA.

    Returns list of dicts with keys:
        - prompt: str (full input text)
        - question: str
        - answer: str
        - chunks: list[str]
        - chunk_token_ids: list[torch.Tensor]
        - full_token_ids: torch.Tensor
        - chunk_token_counts: list[int]
        - total_tokens: int
    """
    rng = random.Random(seed)
    indices = list(range(len(df)))
    rng.shuffle(indices)

    instances: list[dict[str, Any]] = []
    for idx in indices:
        if len(instances) >= num_samples:
            break
        row = df.iloc[idx]
        ctx_list = parse_2wikimqa_context(row.get("context", "[]"))
        if not ctx_list:
            continue

        all_chunks: list[str] = []
        for item in ctx_list:
            text = item.get("text", "")
            if not text:
                continue
            sub = chunk_text(tokenizer, text, max_tokens_per_chunk)
            all_chunks.extend(sub)

        if len(all_chunks) < num_chunks:
            continue

        selected = all_chunks[:num_chunks]
        question = str(row.get("question", ""))
        answer = str(row.get("answer", ""))
        prompt = build_rag_input(selected, question, tokenizer=tokenizer)
        chunk_ids, full_ids = build_rag_input_tokens(tokenizer, selected, question)
        token_counts = [int(cid.shape[1]) for cid in chunk_ids]
        total = int(full_ids.shape[1])

        # Compute chunk offsets in full sequence
        offsets = []
        pos = 0
        for i, cid in enumerate(chunk_ids):
            offsets.append(pos)
            pos += cid.shape[1]
            if i < len(chunk_ids) - 1:
                sep_len = len(tokenizer.encode("\n\n", add_special_tokens=False))
                pos += sep_len

        instances.append(
            {
                "prompt": prompt,
                "question": question,
                "answer": answer,
                "chunks": selected,
                "chunk_token_ids": chunk_ids,
                "full_token_ids": full_ids,
                "chunk_offsets": offsets,
                "chunk_token_counts": token_counts,
                "total_tokens": total,
                "source": "2WikiMQA",
                "dataset_idx": int(idx),
            }
        )

    return instances


def sample_rag_instances_from_musique(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizer,
    num_samples: int,
    max_tokens_per_chunk: int,
    num_chunks: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Sample RAG-style instances from Musique.

    Uses supporting paragraphs first, then distracting ones if needed.
    """
    rng = random.Random(seed)
    indices = list(range(len(df)))
    rng.shuffle(indices)

    instances: list[dict[str, Any]] = []
    for idx in indices:
        if len(instances) >= num_samples:
            break
        row = df.iloc[idx]
        paras = row.get("paragraphs", [])
        if not isinstance(paras, list) or not paras:
            continue

        parsed = parse_musique_paragraphs(paras)
        supporting = [p for p in parsed if p.get("is_supporting", False)]
        distracting = [p for p in parsed if not p.get("is_supporting", False)]
        ordered = supporting + distracting

        all_chunks: list[str] = []
        for p in ordered:
            text = p.get("text", "")
            if not text:
                continue
            sub = chunk_text(tokenizer, text, max_tokens_per_chunk)
            all_chunks.extend(sub)

        if len(all_chunks) < num_chunks:
            continue

        selected = all_chunks[:num_chunks]
        question = str(row.get("question", ""))
        answer = str(row.get("answer", ""))
        prompt = build_rag_input(selected, question, tokenizer=tokenizer)
        chunk_ids, full_ids = build_rag_input_tokens(tokenizer, selected, question)
        token_counts = [int(cid.shape[1]) for cid in chunk_ids]
        total = int(full_ids.shape[1])

        offsets = []
        pos = 0
        for i, cid in enumerate(chunk_ids):
            offsets.append(pos)
            pos += cid.shape[1]
            if i < len(chunk_ids) - 1:
                sep_len = len(tokenizer.encode("\n\n", add_special_tokens=False))
                pos += sep_len

        instances.append(
            {
                "prompt": prompt,
                "question": question,
                "answer": answer,
                "chunks": selected,
                "chunk_token_ids": chunk_ids,
                "full_token_ids": full_ids,
                "chunk_offsets": offsets,
                "chunk_token_counts": token_counts,
                "total_tokens": total,
                "source": "Musique",
                "dataset_idx": int(idx),
            }
        )

    return instances


def build_experiment_dataset(
    tokenizer: PreTrainedTokenizer,
    num_samples: int = 100,
    max_tokens_per_chunk: int = 128,
    num_chunks: int = 6,
    seed: int = 2026,
    musique_ratio: float = 0.5,
) -> list[dict[str, Any]]:
    """Build a balanced dataset from both sources.

    Args:
        musique_ratio: fraction of samples from Musique (rest from 2WikiMQA).
    """
    n_musique = int(num_samples * musique_ratio)
    n_2wiki = num_samples - n_musique

    df_2wiki = load_2wikimqa_df("train")
    df_musique = load_musique_df("train")

    inst_2wiki = sample_rag_instances_from_2wikimqa(
        df_2wiki, tokenizer, n_2wiki, max_tokens_per_chunk, num_chunks, seed
    )
    inst_musique = sample_rag_instances_from_musique(
        df_musique, tokenizer, n_musique, max_tokens_per_chunk, num_chunks, seed + 1
    )

    combined = inst_2wiki + inst_musique
    random.Random(seed + 2).shuffle(combined)
    return combined
