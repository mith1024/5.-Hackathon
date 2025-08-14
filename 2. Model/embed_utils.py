from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from env import EMBEDDER_NAME, LLM_NAME

def load_embedder(device="cpu"):
    return SentenceTransformer(EMBEDDER_NAME, device=device, trust_remote_code=True)

def load_llm(device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(LLM_NAME, trust_remote_code=True)
    model = model.cuda() if device == "cuda" else model.to("cpu")
    return tokenizer, model

def embed_texts(embedder, texts):
    return embedder.encode(texts, convert_to_numpy=True, show_progress_bar=True)

def generate_with_llm(tokenizer, model, prompt, max_new_tokens=256):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    if next(model.parameters()).is_cuda:
        inputs = {k: v.cuda() for k, v in inputs.items()}
    else:
        inputs = {k: v.to("cpu") for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
