from pathlib import Path

# Modelos
EMBEDDER_NAME = "all-MiniLM-L6-v2"  # "nomic-ai/nomic-embed-text-v1" | "all-mpnet-base-v2"
LLM_NAME = "microsoft/Phi-3-mini-4k-instruct"

# Rutas de datos
PDF_DIR = Path(r"C:\Users\KCrentas\OneDrive - NEARUSTECH\Near Us Tech\1. Training\5. Hackathon\1. Data\1. CV")
JD_EXCEL = Path(r"C:\Users\KCrentas\OneDrive - NEARUSTECH\Near Us Tech\1. Training\5. Hackathon\1. Data\2. Job Description\jd.xlsx")
OUTPUT = Path(r"C:\Users\KCrentas\OneDrive - NEARUSTECH\Near Us Tech\1. Training\5. Hackathon\1. Data\3. Output\results.xlsx")

# Dispositivos
EMBED_DEVICE = "cpu"
LLM_DEVICE = "cuda"