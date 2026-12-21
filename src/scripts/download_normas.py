import re
import pandas as pd
from experiments.ingestion import FileDownloader
import hashlib

downloader = FileDownloader("../data/normas")
normas = pd.read_parquet("../data/datasets/normas.parquet")

for _, norma in normas.iterrows():
    print(f"Norma {_ + 1}")
    url = norma["url_texto"]
    if pd.isna(url) or not str(url).strip():
        continue

    urn = norma["urn"]
    curta = urn.removeprefix("urn:lex:br:federal:")
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", curta)   
    downloader.download(url, filename=safe_stem, detect_extension=True)
