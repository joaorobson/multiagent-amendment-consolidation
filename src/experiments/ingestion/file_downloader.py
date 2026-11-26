import asyncio
import io
import mimetypes
import re
import time
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from curl_cffi.requests import AsyncSession
from PIL import Image


class FileDownloader:
    def __init__(
        self,
        output_dir: str | Path,
        camara_imagem_base_url: str = "https://imagem.camara.gov.br",
        impersonate: str = "chrome124",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.camara_imagem_base_url = camara_imagem_base_url
        self.impersonate = impersonate

    @staticmethod
    def _ext_from_header(headers) -> str | None:
        cd = headers.get("Content-Disposition", "") or ""
        match = re.search(
            r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cd, flags=re.IGNORECASE
        )
        if match:
            ext = Path(match.group(1).strip()).suffix.lower()
            if ext:
                return ext

        ct = (headers.get("Content-Type", "") or "").split(";")[0].strip().lower()
        if ct and ct != "application/octet-stream":
            guessed = mimetypes.guess_extension(ct)
            if guessed:
                return ".jpg" if guessed == ".jpe" else guessed.lower()

        return None

    @staticmethod
    def _ext_from_bytes(content: bytes, default: str = ".pdf") -> str:
        header = content[:64].lstrip().lower()
        if header.startswith(b"%pdf-"):
            return ".pdf"
        if header.startswith((b"{\\rtf", b"\\rtf")):
            return ".rtf"
        if header.startswith((b"<!doctype html", b"<html", b"<head", b"<body", b"<div", b"<p")):
            return ".html"
        if header.startswith((b"ii*\x00", b"mm\x00*")):
            return ".tiff"
        if header.startswith(b"pk\x03\x04"):
            return ".docx"
        return default

    @staticmethod
    def _extrair_url_redirecionamento_html(html_text: str, base_url: str) -> str | None:
        match_meta = re.search(
            r"""content=["'][^"']*url=([^"']+)["']""",
            html_text,
            re.I,
        )
        if match_meta:
            return urljoin(base_url, match_meta.group(1).strip())

        match_js = re.search(
            r"""(?:window\.)?location(?:\.href)?\s*=\s*["']([^"']+)["']""",
            html_text,
            re.I,
        )
        if match_js:
            return urljoin(base_url, match_js.group(1).strip())

        soup = BeautifulSoup(html_text, "html.parser")

        link = soup.find(
            "a",
            href=re.compile(
                r"imagem\.camara\.gov\.br|MostraIntegraImagem|montaPdf",
                re.I,
            ),
        )
        if link and link.get("href"):
            return urljoin(base_url, link["href"].strip())

        iframe = soup.find("iframe")
        if iframe and iframe.get("src"):
            return urljoin(base_url, iframe["src"].strip())

        return None

    @staticmethod
    def _extrair_paginas_tiff(soup: BeautifulSoup) -> list[tuple[int, str]]:
        inputs_tiff = soup.find_all("input", class_=re.compile(r"pathTiff", re.I))
        if not inputs_tiff:
            inputs_tiff = soup.find_all(
                "input", attrs={"value": re.compile(r"\.tif", re.I)}
            )

        paginas: list[tuple[int, str]] = []
        for tag in inputs_tiff:
            val = (tag.get("value") or "").strip()
            if not val:
                continue
            try:
                num_pag = int(tag.get("pagina", 0))
            except (ValueError, TypeError):
                num_pag = 9999
            paginas.append((num_pag, val))

        paginas.sort(key=lambda x: x[0])
        return paginas

    @staticmethod
    def _montar_tiff_multipagina(imagens_bytes: list[bytes]) -> bytes:
        frames: list[Image.Image] = []
        for raw in imagens_bytes:
            with Image.open(io.BytesIO(raw)) as img:
                # Garante modo compatível para salvar TIFF multipágina
                frame = img.convert("L" if img.mode == "1" else "RGB").copy()
                frames.append(frame)

        if not frames:
            raise ValueError("Nenhuma imagem válida para compor o TIFF multipágina.")

        buf = io.BytesIO()
        first, rest = frames[0], frames[1:]
        first.save(
            buf,
            format="TIFF",
            save_all=True,
            append_images=rest,
            compression="tiff_deflate",
        )
        for f in frames:
            f.close()
        return buf.getvalue()

    async def _baixar_visualizador_tiff(
        self,
        session: AsyncSession,
        soup: BeautifulSoup,
        timeout: int,
    ) -> bytes | None:
        paginas = self._extrair_paginas_tiff(soup)
        if not paginas:
            return None

        imagens_bytes: list[bytes] = []
        for _, caminho_relativo in paginas:
            caminho_fmt = "/" + caminho_relativo.lstrip("/")
            url_imagem = urljoin(self.camara_imagem_base_url, caminho_fmt)
            resp_img = await session.get(url_imagem, timeout=timeout)
            if resp_img.status_code == 200 and resp_img.content:
                imagens_bytes.append(resp_img.content)
            else:
                print(
                    f"[TIFF] Falha HTTP {resp_img.status_code} ao baixar imagem: {url_imagem}"
                )

        if not imagens_bytes:
            return None

        return await asyncio.to_thread(self._montar_tiff_multipagina, imagens_bytes)

    async def _fetch_recurso(
        self,
        url: str,
        timeout: int,
    ) -> tuple[bytes, str | None, str]:
        async with AsyncSession(impersonate=self.impersonate) as session:
            url_atual = url
            resp = await session.get(url_atual, timeout=timeout)
            resp.raise_for_status()

            content = resp.content
            header_ext = self._ext_from_header(resp.headers)

            # Segue redirecionamentos/links em HTML até PDF ou visualizador
            for _ in range(3):
                if content.startswith(b"%PDF-"):
                    break

                texto_temp = content.decode("latin-1", errors="ignore")
                url_prox = self._extrair_url_redirecionamento_html(texto_temp, url_atual)
                if not url_prox or url_prox == url_atual:
                    break

                resp = await session.get(url_prox.split("#")[0], timeout=timeout)
                resp.raise_for_status()
                content = resp.content
                header_ext = self._ext_from_header(resp.headers)
                url_atual = url_prox

            # Verifica se o HTML contém visualizador TIFF
            if not content.startswith(b"%PDF-"):
                texto_html = content.decode("latin-1", errors="ignore")
                texto_html_lower = texto_html.lower()
                soup = BeautifulSoup(texto_html, "html.parser")

                if soup.find("input", class_=re.compile(r"pathTiff", re.I)) or ".tif" in texto_html_lower:
                    tiff_multipagina = await self._baixar_visualizador_tiff(
                        session=session,
                        soup=soup,
                        timeout=timeout,
                    )
                    if tiff_multipagina:
                        return tiff_multipagina, ".tiff", url_atual

            return content, header_ext, url_atual

    def _run_async(self, coro):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        raise RuntimeError(
            "Loop asyncio já está ativo; chame o método assíncrono adequado."
        )

    def download(
        self,
        url: str,
        filename: str | None = None,
        detect_extension: bool = False,
        max_retries: int = 3,
        timeout: int = 90,
    ) -> Path:
        if filename is None:
            filename = Path(url.split("?", 1)[0]).name or "document"

        stem = Path(filename).stem

        if detect_extension and not Path(filename).suffix:
            cached = list(self.output_dir.glob(f"{stem}.*"))
            if cached:
                print(f"[CACHE] Arquivo já existe: {cached[0]}")
                return cached[0]
        else:
            if not detect_extension and not Path(filename).suffix:
                filename = f"{stem}.pdf"
            output_path = self.output_dir / filename
            if output_path.exists():
                print(f"[CACHE] Arquivo já existe: {output_path}")
                return output_path

        for attempt in range(max_retries + 1):
            try:
                print(f"[DOWNLOAD] Baixando: {url}")
                content, header_ext, _ = self._run_async(
                    self._fetch_recurso(url, timeout=timeout)
                )

                if detect_extension:
                    ext = header_ext or self._ext_from_bytes(content, default=".pdf")
                    if ext == ".tif":
                        ext = ".tiff"
                    final_filename = f"{stem}{ext}"
                else:
                    final_filename = filename

                output_path = self.output_dir / final_filename
                output_path.write_bytes(content)

                print(f"[DOWNLOAD] Salvo em: {output_path}")
                return output_path

            except Exception as e:
                if attempt == max_retries:
                    raise
                delay = 2 ** (attempt + 1)
                print(
                    f"[RETRY] Falha no download ({type(e).__name__}): "
                    f"{e} | tentativa {attempt + 1}/{max_retries} (aguardando {delay}s)"
                )
                time.sleep(delay)

        raise RuntimeError(f"Falha ao baixar arquivo: {url}")