import re
import hashlib
import numpy as np
import pdfplumber
from pathlib import Path

def clean_text(text: str, max_chars: int = 20000) -> str:
    s = re.sub(r"\s+", " ", text).strip().lower()
    s = re.sub(r'\b(experience|skills|responsibilities|professional|work|role|education)\b', '', s)
    s = re.sub(r'[^a-z0-9\s]', '', s)
    return s[:max_chars]

def file_hash(path: Path) -> str:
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

def cache_exists(cache_path: Path) -> bool:
    return Path(cache_path).exists()

def save_cache(cache_path: Path, embeddings, meta):
    np.savez(cache_path, embeddings=embeddings, meta=np.array(meta, dtype=object))

def load_cache(cache_path: Path):
    data = np.load(cache_path, allow_pickle=True)
    return data['embeddings'], list(data['meta'])
