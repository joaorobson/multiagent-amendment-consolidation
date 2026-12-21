from pathlib import Path
import pandas as pd
from lxml import etree
from tqdm import tqdm

from experiments.lexml.lexml_parser_wrapper import LexMLParserWrapper

LEXML_OPTIONS = ["--prof-epigrafe-opcional"]


def save_valid_xml(xml_str: str, output_path: Path, parser: etree.XMLParser) -> None:
    if not xml_str or not xml_str.strip():
        raise ValueError("Parser LexML retornou saída vazia.")
    tree = etree.fromstring(xml_str.strip().encode("utf-8"), parser=parser)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    etree.ElementTree(tree).write(
        str(output_path),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    )


def main() -> None:
    data_dir = Path("../data")
    proposicoes = pd.read_parquet(data_dir / "datasets/proposicoes.parquet")
    proposicoes = proposicoes[proposicoes.tipo != "Veto"]

    txts_dir = data_dir / "proposicoes" / "txts_ajustados"
    xmls_dir = data_dir / "proposicoes" / "xmls_ajustados"
    xmls_dir.mkdir(parents=True, exist_ok=True)

    lexml_parser = LexMLParserWrapper(
        jar_path=str(data_dir / "lexml/lexml-parser-projeto-lei-1.15.8-SNAPSHOT-onejar.jar"),
        java_path="java",
    )
    xml_parser = etree.XMLParser(remove_blank_text=True, encoding="utf-8")

    erros = []
    total = len(proposicoes)

    for idx, prop in tqdm(enumerate(proposicoes.itertuples(), start=1), total=len(proposicoes)):
        prop_id = int(prop.id)
        arquivos = [
            (txts_dir / f"avulso_inicial_{prop_id}.txt", xmls_dir / f"avulso_inicial_{prop_id}.xml"),
            (txts_dir / f"autografo_{prop_id}.txt", xmls_dir / f"autografo_{prop_id}.xml"),
        ]

        for txt_path, xml_path in arquivos:
            if xml_path.exists():
                continue
            try:
                raw_txt = txt_path.read_text(encoding="utf-8")
                
                tipo_norma = prop.urn_norma.split(":")[4]
                parsed_xml = lexml_parser.parse_texto(raw_txt, tipo_norma=tipo_norma, opcoes_extras=LEXML_OPTIONS)
                save_valid_xml(parsed_xml, xml_path, xml_parser)
            except Exception as e:
                erros.append({
                    "id_proposicao": prop_id,
                    "urn_norma": prop.urn_norma,
                    "arquivo": txt_path.name,
                    "erro": f"{type(e).__name__}: {e}",
                })

        if idx % 25 == 0 or idx == total:
            print(f"Progresso: {idx}/{total} proposições verificadas ({len(erros)} erro(s)).")

    if erros:
        erros_path = xmls_dir / "erros_preparse.csv"
        pd.DataFrame(erros).to_csv(erros_path, index=False)
        print(f"Concluído com falhas. Detalhes salvos em: {erros_path}")
    else:
        print("100% dos arquivos convertidos e validados com sucesso.")

if __name__ == "__main__":
    main()