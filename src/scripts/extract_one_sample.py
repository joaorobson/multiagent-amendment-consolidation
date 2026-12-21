from pathlib import Path
from experiments.ingestion import TextExtractor

pdf_dir = Path("../data/proposicoes/pdfs")
txt_dir = Path("../data/proposicoes/txts")

extractor = TextExtractor(pdf_dir, txt_dir)
extractor.extract_text("avulso_inicial_8961.pdf")  # passe paginas_a_remover como 2º arg se precisar

print((txt_dir / "avulso_inicial_8961.txt").read_text(encoding="utf-8"))