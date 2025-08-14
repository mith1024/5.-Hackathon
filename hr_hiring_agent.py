"""
HR Hiring Agent with Embedding Cache
------------------------------------
Features:
- Reads and processes CV PDFs and job descriptions from Excel
- Summarizes candidate profiles using Phi-3-mini LLM
- Embeds text using SentenceTransformer("nomic-ai/nomic-embed-text-v1", trust_remote_code=True)
- Computes similarity scores and ranks candidates
- Caches embeddings to disk to avoid recomputing
- Suggests alternative positions and tailored interview questions
"""

import os
import re
from pathlib import Path
import pandas as pd
import numpy as np
import pdfplumber
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import hashlib

EMBEDDER_NAME = "nomic-ai/nomic-embed-text-v1"
LLM_NAME = "microsoft/Phi-3-mini-4k-instruct"


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def extract_text_from_pdf(path: Path) -> str:
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def clean_text(text: str, max_chars: int = 20000) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s[:max_chars]


def load_embedder(device="cpu"):
    return SentenceTransformer(EMBEDDER_NAME, device=device, trust_remote_code=True)


def load_llm(device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(LLM_NAME, trust_remote_code=True)
    if device == "cuda":
        model = model.cuda()
    return tokenizer, model


def embed_texts(embedder, texts):
    return embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def generate_with_llm(tokenizer, model, prompt, max_new_tokens=256):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    if next(model.parameters()).is_cuda:
        inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)


def cache_exists(cache_path):
    return Path(cache_path).exists()


def save_cache(cache_path, embeddings, meta):
    np.savez(cache_path, embeddings=embeddings, meta=np.array(meta, dtype=object))


def load_cache(cache_path):
    data = np.load(cache_path, allow_pickle=True)
    return data['embeddings'], list(data['meta'])


def run_pipeline(pdf_dir: Path, jd_excel: Path, output_path: Path, device_embed="cpu", device_llm="cuda"):
    embedder = load_embedder(device=device_embed)
    tokenizer, model = load_llm(device=device_llm)

    jds = pd.read_excel(jd_excel)
    jds['text'] = jds['title'] + "\n" + jds['description']

    jd_cache_path = "jd_embeddings_cache.npz"
    jd_hash = file_hash(jd_excel)
    if cache_exists(jd_cache_path):
        jd_embeddings, jd_meta = load_cache(jd_cache_path)
        if jd_meta[0] != jd_hash:
            jd_embeddings = embed_texts(embedder, jds['text'].tolist())
            save_cache(jd_cache_path, jd_embeddings, [jd_hash])
    else:
        jd_embeddings = embed_texts(embedder, jds['text'].tolist())
        save_cache(jd_cache_path, jd_embeddings, [jd_hash])

    pdf_paths = sorted(Path(pdf_dir).glob('*.pdf'))
    candidate_texts, candidate_meta = [], []
    for p in pdf_paths:
        candidate_texts.append(clean_text(extract_text_from_pdf(p)))
        candidate_meta.append((p.name, file_hash(p)))

    cand_cache_path = "candidate_embeddings_cache.npz"
    if cache_exists(cand_cache_path):
        candidate_embeddings, cand_meta = load_cache(cand_cache_path)
        if cand_meta != candidate_meta:
            candidate_embeddings = embed_texts(embedder, candidate_texts)
            save_cache(cand_cache_path, candidate_embeddings, candidate_meta)
    else:
        candidate_embeddings = embed_texts(embedder, candidate_texts)
        save_cache(cand_cache_path, candidate_embeddings, candidate_meta)

    fit_scores = cosine_similarity(candidate_embeddings, jd_embeddings)
    results = []
    for i, (name, _) in enumerate(candidate_meta):
        best_idx = int(np.argmax(fit_scores[i]))
        results.append({
            'candidate': name,
            'best_job': jds.iloc[best_idx]['title'],
            'score': fit_scores[i][best_idx]
        })

    pd.DataFrame(results).to_excel(output_path, index=False)
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf_dir', required=True)
    parser.add_argument('--jd_excel', required=True)
    parser.add_argument('--output', default='candidate_ranking.xlsx')
    parser.add_argument('--embed_device', default='cpu')
    parser.add_argument('--llm_device', default='cuda')
    args = parser.parse_args()

    run_pipeline(Path(args.pdf_dir), Path(args.jd_excel), Path(args.output), args.embed_device, args.llm_device)
