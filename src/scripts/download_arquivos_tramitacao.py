from pathlib import Path
import shutil
import pandas as pd
from tqdm import tqdm

from experiments.ingestion import FileDownloader, TextExtractor
from experiments.utils.datasets import get_pages_with_substitutive


BASE_DIR = Path("../data")
DATASETS_DIR = BASE_DIR / "datasets"

TIPOS_ARQUIVO = ["proposicoes", "relatorios", "emendas"]

# Deixe False para reaproveitar os TXTs já gerados com conteúdo e não baixar de novo
LIMPAR_PASTAS_ANTES = False


def limpar_pastas_tipo(tipo_arquivo: str) -> None:
    for subpasta in ("pdfs", "txts"):
        pasta = BASE_DIR / tipo_arquivo / subpasta
        if pasta.exists():
            shutil.rmtree(pasta)
        pasta.mkdir(parents=True, exist_ok=True)
        print(f"[LIMPEZA] Recriada pasta: {pasta}")


def txt_tem_conteudo(txt_path: Path) -> bool:
    if not txt_path.exists() or not txt_path.is_file():
        return False
    if txt_path.stat().st_size == 0:
        return False
    return bool(txt_path.read_text(encoding="utf-8", errors="ignore").strip())


def registrar_status_documento(
    tipo_arquivo: str,
    registro_id,
    stem: str,
    url: str,
    saved_path: Path | None,
    txt_path: Path,
    erro: str | None = None,
    extensao_fallback: str | None = None,
) -> dict:
    if saved_path and saved_path.suffix:
        ext_origem = saved_path.suffix.lower()
    else:
        ext_origem = extensao_fallback

    tem_txt = txt_path.exists() and txt_path.is_file()

    if tem_txt:
        texto = txt_path.read_text(encoding="utf-8", errors="ignore")
        num_chars = len(texto)
        num_chars_stripped = len(texto.strip())
        num_palavras = len(texto.split())
    else:
        num_chars = 0
        num_chars_stripped = 0
        num_palavras = 0

    url_str = str(url).strip() if pd.notna(url) else ""
    url_valida = bool(url_str) and url_str.lower() not in {"none", "nan"}

    if erro:
        status = f"erro:{erro}"
    elif not url_valida:
        status = "sem_url"
    elif not tem_txt or num_chars_stripped == 0:
        status = "txt_vazio_ou_ausente"
    else:
        status = "ok"

    return {
        "tipo_arquivo": tipo_arquivo,
        "id": registro_id,
        "stem": stem,
        "url": url,
        "extensao_origem": ext_origem,
        "num_chars": num_chars,
        "num_chars_stripped": num_chars_stripped,
        "num_palavras": num_palavras,
        "status": status,
    }


def processar_documento(
    downloader: FileDownloader,
    text_extractor: TextExtractor,
    url: str,
    stem: str,
    tipo_arquivo: str,
    registro_id,
    paginas_a_remover: list | None = None,
    extensoes_anteriores: dict[str, str] | None = None,
) -> dict:
    """
    Pula download e extração se o TXT já existir e tiver conteúdo.
    Caso contrário, baixa o documento, extrai para TXT, remove o arquivo original
    após gerar o TXT e retorna o registro de status.
    """
    txt_path = Path(text_extractor.txts_path) / f"{stem}.txt"
    extensao_fallback = (
        extensoes_anteriores.get(stem) if extensoes_anteriores else None
    )
    saved_path: Path | None = None
    erro: str | None = None

    try:
        # TXT já gerado e com conteúdo: não baixa nem extrai novamente
        if txt_tem_conteudo(txt_path):
            return registrar_status_documento(
                tipo_arquivo=tipo_arquivo,
                registro_id=registro_id,
                stem=stem,
                url=url,
                saved_path=None,
                txt_path=txt_path,
                extensao_fallback=extensao_fallback,
            )

        url_str = str(url).strip() if pd.notna(url) else ""
        if not url_str or url_str.lower() in {"none", "nan"}:
            return registrar_status_documento(
                tipo_arquivo=tipo_arquivo,
                registro_id=registro_id,
                stem=stem,
                url=url,
                saved_path=None,
                txt_path=txt_path,
                extensao_fallback=extensao_fallback,
            )

        saved_path = downloader.download(url_str, filename=stem, detect_extension=True)

        if saved_path and saved_path.exists():
            text_extractor.extract_text(saved_path.name, paginas_a_remover)

            if txt_tem_conteudo(txt_path):
                saved_path.unlink(missing_ok=True)

    except Exception as e:
        erro = f"{type(e).__name__}: {e}"
        print(f"[ERRO] {stem} ({url}): {erro}")

    return registrar_status_documento(
        tipo_arquivo=tipo_arquivo,
        registro_id=registro_id,
        stem=stem,
        url=url,
        saved_path=saved_path,
        txt_path=txt_path,
        erro=erro,
        extensao_fallback=extensao_fallback,
    )


def processar_emendas(
    df,
    downloader,
    text_extractor,
    extensoes_anteriores: dict[str, str] | None = None,
) -> pd.DataFrame:
    registros = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Emendas"):
        registros.append(
            processar_documento(
                downloader=downloader,
                text_extractor=text_extractor,
                url=row.url_doc,
                stem=f"emenda_{row.id}",
                tipo_arquivo="emendas",
                registro_id=row.id,
                extensoes_anteriores=extensoes_anteriores,
            )
        )
    return pd.DataFrame(registros)


def processar_relatorios(
    df,
    downloader,
    text_extractor,
    dict_paginas,
    extensoes_anteriores: dict[str, str] | None = None,
) -> pd.DataFrame:
    registros = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Relatórios"):
        registros.append(
            processar_documento(
                downloader=downloader,
                text_extractor=text_extractor,
                url=row.url_doc,
                stem=f"relatorio_{row.id}",
                tipo_arquivo="relatorios",
                registro_id=row.id,
                paginas_a_remover=dict_paginas.get(str(row.id), []),
                extensoes_anteriores=extensoes_anteriores,
            )
        )
    return pd.DataFrame(registros)


def processar_proposicoes(
    df,
    downloader,
    text_extractor,
    extensoes_anteriores: dict[str, str] | None = None,
) -> pd.DataFrame:
    registros = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Proposições"):
        documentos = [
            (row.avulso_inicial_url_doc, f"avulso_inicial_{row.id}"),
            (row.autografo_url_doc, f"autografo_{row.id}"),
        ]
        for url, stem in documentos:
            registros.append(
                processar_documento(
                    downloader=downloader,
                    text_extractor=text_extractor,
                    url=url,
                    stem=stem,
                    tipo_arquivo="proposicoes",
                    registro_id=row.id,
                    extensoes_anteriores=extensoes_anteriores,
                )
            )
    return pd.DataFrame(registros)


def main():
    paginas_com_substitutivo = pd.read_csv(
        DATASETS_DIR / "paginas_com_substitutivo.csv"
    )
    dict_paginas = get_pages_with_substitutive(paginas_com_substitutivo)

    processadores = {
        #"emendas": processar_emendas,
        #"relatorios": processar_relatorios,
        "proposicoes": processar_proposicoes,
    }

    for tipo_arquivo in TIPOS_ARQUIVO:
        print(f"\n{'=' * 60}")
        print(f"Processando: {tipo_arquivo}")
        print(f"{'=' * 60}")

        if LIMPAR_PASTAS_ANTES:
            limpar_pastas_tipo(tipo_arquivo)

        pdf_dir = BASE_DIR / tipo_arquivo / "pdfs"
        txt_dir = BASE_DIR / tipo_arquivo / "txts"
        log_path = DATASETS_DIR / f"{tipo_arquivo}_extracao_log.parquet"

        extensoes_anteriores: dict[str, str] = {}
        if not LIMPAR_PASTAS_ANTES and log_path.exists():
            df_log_ant = pd.read_parquet(log_path)
            if {"stem", "extensao_origem"}.issubset(df_log_ant.columns):
                validas = df_log_ant.dropna(subset=["stem", "extensao_origem"])
                extensoes_anteriores = dict(
                    zip(validas["stem"], validas["extensao_origem"])
                )

        downloader = FileDownloader(pdf_dir)
        text_extractor = TextExtractor(pdf_dir, txt_dir)

        df = pd.read_parquet(DATASETS_DIR / f"{tipo_arquivo}.parquet")

        processador = processadores[tipo_arquivo]

        if tipo_arquivo == "relatorios":
            df_log = processador(
                df,
                downloader,
                text_extractor,
                dict_paginas,
                extensoes_anteriores=extensoes_anteriores,
            )
        else:
            df_log = processador(
                df,
                downloader,
                text_extractor,
                extensoes_anteriores=extensoes_anteriores,
            )

        df_log.to_parquet(log_path, index=False)

        print(f"\n[LOG] Salvo em: {log_path}")
        print(df_log["status"].value_counts(dropna=False))
        print(df_log["extensao_origem"].value_counts(dropna=False))


if __name__ == "__main__":
    main()