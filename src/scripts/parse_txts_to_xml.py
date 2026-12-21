import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from experiments.lexml import LexMLParserWrapper
from experiments.runner import load_ignored_ids

LEXML_OPTIONS = ["--prof-epigrafe-opcional"]
FILE_PATTERN = re.compile(r"^(avulso_inicial|autografo)_(\d+)\.txt$")


def save_valid_xml(xml_str: str, output_path: Path, parser: etree.XMLParser) -> None:
    if not xml_str or not xml_str.strip():
        raise ValueError("Parser LexML retornou saída vazia.")
    clean = xml_str.strip()
    start = clean.find("<")
    if start > 0:
        clean = clean[start:]
    tree = etree.fromstring(clean.encode("utf-8"), parser=parser)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    etree.ElementTree(tree).write(
        str(output_path),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Converte arquivos avulso_inicial_<id>.txt e autografo_<id>.txt de uma pasta "
            "para XML LexML, salvando o relatório de eventuais erros do parser."
        )
    )
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "proposicoes" / "txts_ajustados_2020_95" / "prontos",
        help="Pasta de entrada com os arquivos .txt.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "proposicoes" / "xmls_2020_95",
        help="Pasta de saída onde os arquivos .xml serão gravados.",
    )
    parser.add_argument(
        "--proposicoes-parquet",
        type=Path,
        default=PROJECT_ROOT / "data" / "datasets" / "proposicoes.parquet",
        help="Parquet de proposições usado para consultar tipo_norma a partir de urn_norma.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regera arquivos .xml mesmo que já existam na pasta de saída.",
    )
    parser.add_argument(
        "--ignore-ids",
        type=str,
        default=None,
        help="IDs de proposições a ignorar separados por vírgula (ex.: 10061,10400).",
    )
    parser.add_argument(
        "--ignore-file",
        type=Path,
        default=None,
        help="Arquivo .txt com IDs de proposições a ignorar (um por linha; '#' para comentários).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita a quantidade de arquivos .txt processados (útil para teste rápido).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_dir: Path = args.in_dir.resolve()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ignored_ids = load_ignored_ids(args.ignore_ids, args.ignore_file)

    proposicoes = pd.read_parquet(args.proposicoes_parquet)
    urn_by_prop_id: dict[int, str] = {
        int(row.id): str(row.urn_norma)
        for row in proposicoes[["id", "urn_norma"]].itertuples(index=False)
    }

    all_txt_files = sorted(in_dir.glob("*.txt"))
    txt_files: list[Path] = []
    ignored_files_count = 0
    for p in all_txt_files:
        m = FILE_PATTERN.match(p.name)
        if m and int(m.group(2)) in ignored_ids:
            ignored_files_count += 1
            continue
        txt_files.append(p)

    if args.limit is not None:
        txt_files = txt_files[: args.limit]

    if not txt_files:
        print(f"Nenhum arquivo .txt elegível encontrado em: {in_dir}")
        return

    lexml_parser = LexMLParserWrapper(
        jar_path=str(
            PROJECT_ROOT / "data" / "lexml" / "lexml-parser-projeto-lei-1.15.8-SNAPSHOT-onejar.jar"
        ),
        java_path="java",
    )
    xml_parser = etree.XMLParser(remove_blank_text=True, encoding="utf-8")

    print(f"Entrada   : {in_dir} ({len(txt_files)} arquivo(s), {ignored_files_count} ignorado(s) por ID)")
    print(f"Saída     : {out_dir}")
    print(f"Java      : {lexml_parser.java_path}\n")

    ok_count = 0
    skipped_count = 0
    erros: list[dict] = []

    for idx, txt_path in enumerate(txt_files, start=1):
        xml_path = out_dir / f"{txt_path.stem}.xml"
        if xml_path.exists() and not args.overwrite:
            skipped_count += 1
            print(f"[{idx}/{len(txt_files)}] SKIP (já existe): {xml_path.name}")
            continue

        match = FILE_PATTERN.match(txt_path.name)
        prop_id = int(match.group(2)) if match else None
        urn_norma = urn_by_prop_id.get(prop_id) if prop_id is not None else None
        tipo_norma = urn_norma.split(":")[4] if urn_norma and len(urn_norma.split(":")) > 4 else None

        try:
            raw_txt = txt_path.read_text(encoding="utf-8")
            parsed_xml, parser_errors = lexml_parser.parse_texto_com_erros(
                raw_txt,
                tipo_norma=tipo_norma,
                opcoes_extras=LEXML_OPTIONS,
            )
            save_valid_xml(parsed_xml, xml_path, xml_parser)
            ok_count += 1

            if parser_errors:
                print(
                    f"[{idx}/{len(txt_files)}] OK COM AVISOS ({len(parser_errors)}): {xml_path.name}"
                )
                erros.append(
                    {
                        "arquivo": txt_path.name,
                        "id_proposicao": prop_id,
                        "urn_norma": urn_norma,
                        "status": "parsed_with_warnings",
                        "num_erros_parser": len(parser_errors),
                        "erro": " | ".join(parser_errors),
                    }
                )
            else:
                print(f"[{idx}/{len(txt_files)}] OK (0 erros): {xml_path.name}")

        except Exception as exc:
            print(f"[{idx}/{len(txt_files)}] ERRO: {txt_path.name} -> {type(exc).__name__}: {exc}")
            erros.append(
                {
                    "arquivo": txt_path.name,
                    "id_proposicao": prop_id,
                    "urn_norma": urn_norma,
                    "status": "failed",
                    "num_erros_parser": -1,
                    "erro": f"{type(exc).__name__}: {exc}",
                }
            )

    print(
        f"\nResumo: {ok_count} gerado(s), {skipped_count} ignorado(s), "
        f"{sum(1 for e in erros if e['status'] == 'failed')} falha(s), "
        f"{sum(1 for e in erros if e['status'] == 'parsed_with_warnings')} com avisos do parser."
    )

    if erros:
        erros_path = out_dir / "erros_parse.csv"
        pd.DataFrame(erros).to_csv(erros_path, index=False, encoding="utf-8")
        print(f"Relatório salvo em: {erros_path}")


if __name__ == "__main__":
    main()
