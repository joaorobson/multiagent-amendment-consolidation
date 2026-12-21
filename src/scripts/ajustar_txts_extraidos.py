import argparse
from pathlib import Path
import re

_PADROES_RUIDO = [
    re.compile(r"^\s*C\s*Â\s*M\s*A\s*R\s*A\s+D\s*O\s*S\s+D\s*E\s*P\s*U\s*T\s*A\s*D\s*O\s*S\s*$"),
    re.compile(r"^\s*\*CD\d+\*\s*$"),
    re.compile(r"^\s*Assinado eletronicamente pelo\(a\).*$"),
    re.compile(r"^\s*RDF\s+n\.\d+\s*$"),
    re.compile(r"^\s*Apresentação:\s+\d{2}/\d{2}/\d{4}.*$"),
    re.compile(r"^\s*RDF\s+\d+\s*=>.*$"),
    re.compile(r"^\s*\d{1,3}\s*$"),  # número de página isolado
]

_RE_INICIO_DISPOSITIVO = re.compile(
    r'^(?:["“”\'\(]\s*)?'
    r'(?:'
    r'Art\.\s*\d+'
    r'|§\s*\d+'
    r'|Parágrafo\s+único\b'
    r'|[IVXLCDM]+(?:-[A-Z0-9]+)?\s*-\s+'
    r'|[a-z]\)\s+'
    r'|\d+\.\s+'
    r'|\.{5,}'
    r'|(?:LIVRO|TÍTULO|CAPÍTULO|SEÇÃO|SUBSEÇÃO|PARTE)\s+[IVXLCDM\d]+\b'
    r')'
)

_RE_INICIO_ARTICULACAO = re.compile(
    r'^(?:["“”\'\(]\s*)?'
    r'(?:Art\.\s*1[º°o]?\b|(?:LIVRO|TÍTULO|CAPÍTULO|PARTE)\s+(?:I|1|ÚNICO|GERAL|ESPECIAL)\b)',
    re.IGNORECASE,
)

_RE_PREAMBULO = re.compile(
    r'^(?:As\s+Mesas\s+da\s+Câmara|O\s+Congresso\s+Nacional|O\s+Presidente\s+da\s+República|'
    r'A\s+Presidenta\s+da\s+República|A\s+Câmara\s+dos\s+Deputados|O\s+Senado\s+Federal)\b.*:\s*$',
    re.IGNORECASE,
)


def _remover_ruidos_pagina(texto: str) -> str:
    linhas_limpas: list[str] = []
    for linha in texto.splitlines():
        if any(p.match(linha) for p in _PADROES_RUIDO):
            continue
        linhas_limpas.append(linha)
    return "\n".join(linhas_limpas)


def _reconstruir_paragrafos_pdf(texto: str) -> str:
    texto = texto.replace("\r\n", "\n").replace("\r", "\n").strip()
    blocos = re.split(r"\n\s*\n", texto)
    paragrafos: list[str] = []

    for bloco in blocos:
        acumulado = ""
        for linha_bruta in bloco.splitlines():
            linha = linha_bruta.strip()
            if not linha:
                continue

            if not acumulado:
                acumulado = linha
            elif _RE_INICIO_DISPOSITIVO.match(linha):
                paragrafos.append(re.sub(r"\s{2,}", " ", acumulado))
                acumulado = linha
            elif re.search(r"[a-zà-ÿ]-$", acumulado) and re.match(r"^[a-zà-ÿ]", linha):
                acumulado = acumulado[:-1] + linha
            else:
                acumulado = f"{acumulado} {linha}"

        if acumulado:
            paragrafos.append(re.sub(r"\s{2,}", " ", acumulado))

    return "\n\n".join(paragrafos)


def _garantir_ementa_antes_preambulo(texto: str) -> str:
    """
    Ajusta documentos (como Emendas Constitucionais) em que o preâmbulo aparece
    antes da ementa no PDF, adequando à gramática Epígrafe -> Ementa -> Preâmbulo do LexML.
    """
    paragrafos = [p.strip() for p in texto.split("\n\n") if p.strip()]

    idx_art = next(
        (i for i, p in enumerate(paragrafos) if _RE_INICIO_ARTICULACAO.match(p)),
        len(paragrafos),
    )
    preliminares = paragrafos[:idx_art]
    idx_preamb = next((i for i, p in enumerate(preliminares) if _RE_PREAMBULO.match(p)), None)

    if idx_preamb is not None and idx_preamb < len(preliminares) - 1:
        antes = preliminares[:idx_preamb]
        preambulo = preliminares[idx_preamb]
        ementa = " ".join(preliminares[idx_preamb + 1 :])
        paragrafos = [*antes, ementa, preambulo, *paragrafos[idx_art:]]

    return "\n\n".join(paragrafos)


def _sanitizar_texto_lexml(texto: str) -> str:
    if not texto:
        return texto

    texto = texto.replace("–", "-").replace("—", "-")
    texto = texto.replace("°", "º")
    texto = re.sub(r"(?<![R$])\$\s*(\d+[º°o]?|único\b)", r"§ \1", texto)

    texto = _remover_ruidos_pagina(texto)
    texto = _reconstruir_paragrafos_pdf(texto)
    texto = _garantir_ementa_antes_preambulo(texto)
    texto = re.sub(
        r"^([IVXLCDM]+(?:-[A-Z0-9]+(?=\s*-))*)\s*-\s*",
        r"\1 - ",
        texto,
        flags=re.MULTILINE,
    )

    return texto


def main() -> None:
    parser = argparse.ArgumentParser(description="Ajusta TXTs extraídos de PDFs para o parser LexML.")
    parser.add_argument("--in-dir", type=Path, default=Path("../data/proposicoes/txts"))
    parser.add_argument("--out-dir", type=Path, default=Path("../data/proposicoes/txts_ajustados_2020_90"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arquivos = sorted(args.in_dir.glob("*.txt"))

    processados = 0
    for arquivo in arquivos:
        destino = args.out_dir / arquivo.name
        if destino.exists() and not args.overwrite:
            continue
        conteudo_ajustado = _sanitizar_texto_lexml(arquivo.read_text(encoding="utf-8"))
        destino.write_text(conteudo_ajustado, encoding="utf-8")
        processados += 1

    print(f"Concluído: {processados} arquivo(s) gravado(s) em {args.out_dir} (total na origem: {len(arquivos)}).")


if __name__ == "__main__":
    main()