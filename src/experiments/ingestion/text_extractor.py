import os
from typing import List
from bs4 import BeautifulSoup
from PIL import Image, ImageSequence
import fitz
import pytesseract
from striprtf.striprtf import rtf_to_text
from docx import Document

class TextExtractor:
    def __init__(
        self,
        pdfs_path: str,
        txts_path: str,
        lang: str = "por",
        document_root: str = "data",
    ) -> None:
        self.pdfs_path = pdfs_path
        self.txts_path = txts_path
        self.lang = lang
        self.document_root = document_root

        print("[INIT] TextExtractor inicializado")
        print(f"[INIT] pdfs_path={self.pdfs_path}")
        print(f"[INIT] lang={self.lang}")
        print(f"[INIT] document_root={self.document_root}")

    def store_txt(self, content: str, filename: str) -> None:
        if not os.path.exists(self.txts_path):
            os.makedirs(self.txts_path)
            print(f"[STORE] Pasta criada: {self.txts_path}")

        filepath = os.path.join(self.txts_path, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"[STORE] Arquivo salvo: {filepath}")

    def _ls_to_local_path(self, ls_path):
        prefix = "/data/local-files/?d="
        relative = ls_path.replace(prefix, "")
        local_path = os.path.join(self.document_root, relative)

        print("[PATH] LS -> Local")
        print(f"       origem: {ls_path}")
        print(f"       local : {local_path}")

        return local_path

    def extract_page_with_ocr(self, page, zoom=3):
        print(f"[OCR] Renderizando página com zoom={zoom}")

        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)

        img = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples,
        )

        print("[OCR] Aplicando pytesseract...")

        text = pytesseract.image_to_string(img, lang=self.lang)

        print(f"[OCR] Extração concluída ({len(text)} chars)")

        return text

    def _extract_rtf_text(self, filepath: str) -> str:
        print(f"[RTF] Processando: {filepath}")

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            rtf_content = f.read()

        text = rtf_to_text(rtf_content) or ""
        print(f"[RTF] Texto extraído ({len(text)} chars)")
        return text

    def _extract_pdf_text(self, filepath: str, pages_to_remove: List[List[int]] = None) -> str:
        print(f"\n[PDF] Processando: {filepath}")

        doc = fitz.open(filepath)

        # -------------------------------------------------------------
        # VALIDAÇÃO E LÓGICA DE EXCLUSÃO DE PÁGINAS
        # -------------------------------------------------------------
        if pages_to_remove:
            if not isinstance(pages_to_remove, list):
                raise TypeError("O parâmetro 'pages_to_remove' deve ser uma lista.")

            indices_para_remover = set()
            for item in pages_to_remove:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(
                        f"Cada intervalo deve ser uma lista/tupla com exatamente 2 membros. Inválido: {item}"
                    )

                inicio, fim = item
                for p in range(inicio, fim + 1):
                    indices_para_remover.add(p - 1)  # Converte para índice 0

            indices_ordenados = sorted(list(indices_para_remover), reverse=True)

            print(f"[PDF] Removendo páginas (índices 0-based): {indices_ordenados}")
            for idx in indices_ordenados:
                if 0 <= idx < len(doc):
                    doc.delete_page(idx)

        print(f"[PDF] Total páginas (após remoções): {len(doc)}")

        if len(doc) == 0:
            print("[PDF] Aviso: O documento ficou sem páginas após a remoção.")
            doc.close()
            return ""

        first_page_text = doc[0].get_text().strip()

        use_ocr = len(first_page_text) < 100

        print(f"[PDF] OCR necessário? {use_ocr}")

        all_text = ""

        for page_num, page in enumerate(doc):
            print(f"[PDF] Página {page_num}")

            if use_ocr:
                text = self.extract_page_with_ocr(page)
            else:
                # Extrai por blocos estruturais (parágrafos)
                blocos = page.get_text("blocks")
                text = ""

                for b in blocos:
                    texto_do_bloco = b[4].replace("\n", " ").strip()
                    if texto_do_bloco:
                        text += texto_do_bloco + "\n"

                print(f"[PDF] Texto nativo extraído ({len(text)} chars)")

            all_text += text + "\n"

        doc.close()
        return all_text
    
    def _extract_tiff_text(self, filepath: str) -> str:
            print(f"[TIFF] Processando: {filepath}")
            textos_paginas = []

            with Image.open(filepath) as img:
                for idx, frame in enumerate(ImageSequence.Iterator(img), start=1):
                    frame_rgb = frame.convert("RGB")
                    texto_pag = pytesseract.image_to_string(frame_rgb, lang=self.lang).strip()
                    if texto_pag:
                        textos_paginas.append(f"--- Página {idx} ---\n{texto_pag}")

            texto_final = "\n\n".join(textos_paginas).strip()
            print(f"[TIFF] Texto extraído ({len(texto_final)} chars)")
            return texto_final
    
    def _extract_html_text(self, filepath: str) -> str:
        print(f"[HTML] Processando: {filepath}")

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            html_content = f.read()

        soup = BeautifulSoup(html_content, "html.parser")

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        linhas = [
            " ".join(linha.split())
            for linha in soup.get_text("\n").splitlines()
            if linha.strip()
        ]
        text = "\n".join(linhas)

        print(f"[HTML] Texto extraído ({len(text)} chars)")
        return text

    def _extract_docx_text(self, filepath: str) -> str:
        print(f"[DOCX] Processando: {filepath}")
        doc = Document(filepath)
        partes: list[str] = []

        for p in doc.paragraphs:
            texto = " ".join(p.text.split()).strip()
            if texto:
                partes.append(texto)

        for table in doc.tables:
            for row in table.rows:
                celulas = [" ".join(cell.text.split()).strip() for cell in row.cells]
                celulas = [c for c in celulas if c]
                if celulas:
                    partes.append(" | ".join(celulas))

        texto_final = "\n".join(partes).strip()
        print(f"[DOCX] Texto extraído ({len(texto_final)} chars)")
        return texto_final

    def extract_text(self, filename: str, pages_to_remove: List[List[int]] = None) -> str:
        """
        Extrai o texto de PDF ou RTF e salva como .txt.
        Para PDFs, permite excluir páginas por intervalos.
        Exemplo: pages_to_remove = [[3, 5], [8, 9]] (indexado a partir de 1).
        """
        txt_filename = os.path.splitext(filename)[0] + ".txt"
        txt_filepath = os.path.join(self.txts_path, txt_filename)

        if os.path.exists(txt_filepath):
            print(f"[CACHE] O arquivo já existe, pulando extração: {txt_filepath}")
            with open(txt_filepath, "r", encoding="utf-8") as f:
                return f.read()

        filepath = os.path.join(self.pdfs_path, filename)
        ext = os.path.splitext(filepath)[1].lower()

        if ext == ".pdf":
            content = self._extract_pdf_text(filepath, pages_to_remove)
        elif ext == ".rtf":
            content = self._extract_rtf_text(filepath)
        elif ext in (".html", ".htm"):
            content = self._extract_html_text(filepath)
        elif ext in (".tif", ".tiff"):
            content = self._extract_tiff_text(filepath)
        elif ext == ".docx":
            content = self._extract_docx_text(filepath)
        else:
            print(f"[AVISO] Extensão não suportada para '{filename}' ({ext}), pulando.")
            return None

        self.store_txt(content, txt_filename)
        return content