from env import PDF_DIR, JD_EXCEL, OUTPUT, EMBED_DEVICE, LLM_DEVICE
from pipeline import run_pipeline

if __name__ == "__main__":
    run_pipeline(PDF_DIR, JD_EXCEL, OUTPUT, EMBED_DEVICE, LLM_DEVICE)
