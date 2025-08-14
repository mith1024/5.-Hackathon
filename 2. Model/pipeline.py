import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from io_utils import clean_text, file_hash, extract_text_from_pdf, cache_exists, save_cache, load_cache
from embed_utils import load_embedder, load_llm, embed_texts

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
        cand_meta = [tuple(x) for x in cand_meta]
        if cand_meta != candidate_meta:
            candidate_embeddings = embed_texts(embedder, candidate_texts)
            save_cache(cand_cache_path, candidate_embeddings, candidate_meta)
    else:
        candidate_embeddings = embed_texts(embedder, candidate_texts)
        save_cache(cand_cache_path, candidate_embeddings, candidate_meta)

    fit_scores = cosine_similarity(normalize(candidate_embeddings), normalize(jd_embeddings))
    fit_scores = (fit_scores - fit_scores.min()) / (fit_scores.max() - fit_scores.min())

    df_scores = pd.DataFrame(fit_scores, columns=jds['title'], index=[c[0] for c in candidate_meta])
    df_scores.index.name = 'candidate'
    df_scores.to_excel(output_path)
    print(f"Saved wide-format results to {output_path}")
