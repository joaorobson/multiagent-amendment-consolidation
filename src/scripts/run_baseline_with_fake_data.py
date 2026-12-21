import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from lxml import etree

from experiments.baseline.manager import BaselineManager
from experiments.eval import (
    BERTScoreEvaluator,
    EvaluationPipeline,
    LLMAsAJudgeEvaluator,
    XMLEvaluator,
)
from experiments.lexml.lexml_parser_wrapper import LexMLParserWrapper
from experiments.llm import FakeLLMClient, OpenAIClient
from experiments.utils import SQLiteStorage
from models import ModoAvaliacao

LEXML_OPTIONS = ["--prof-epigrafe-opcional"]


def save_xml(xml_str: str, output_path: Path, parser: etree.XMLParser) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree = etree.fromstring(xml_str.strip().encode("utf-8"), parser=parser)
    etree.ElementTree(tree).write(
        str(output_path),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    )


def load_or_parse_xml(
    xml_path: Path,
    txt_path: Path,
    lexml_parser: LexMLParserWrapper,
    tipo_norma: str | None = None,
) -> str:
    if xml_path.exists():
        return xml_path.read_text(encoding="utf-8")

    raw_txt = txt_path.read_text(encoding="utf-8")
    return lexml_parser.parse_texto(
        raw_txt,
        tipo_norma=tipo_norma,
        opcoes_extras=LEXML_OPTIONS,
    )


def urn_to_slug(urn: str) -> str:
    return urn.replace(":", "_").replace(";", "_").replace("/", "_")


def save_metrics_df(all_results: list[dict[str, Any]], metrics_path: Path) -> pd.DataFrame:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(all_results)

    for col in results_df.columns:
        if results_df[col].dtype == "object":
            results_df[col] = results_df[col].apply(
                lambda x: json.dumps(x, default=str, ensure_ascii=False)
                if isinstance(x, (dict, list))
                else (str(x) if x is not None else None)
            )

    results_df = results_df.drop_duplicates(
        subset=["mode", "urn_norma", "id_proposicao", "step_idx"],
        keep="last",
    )
    results_df.to_parquet(metrics_path, index=False)
    return results_df


def evaluate_norm(
    norm_row,
    norm_propositions: pd.DataFrame,
    applicable_amendments_by_prop: dict[int, list],
    baseline_manager: BaselineManager,
    lexml_parser: LexMLParserWrapper,
    eval_pipeline: EvaluationPipeline,
    txts_dir: Path,
    xmls_dir: Path,
    out_dir: Path,
    xml_parser: etree.XMLParser,
    mode: ModoAvaliacao = ModoAvaliacao.STEP_BY_STEP,
) -> list[dict]:
    current_xml = None
    results = []
    mode_value = mode.value if hasattr(mode, "value") else str(mode)
    tipo_norma = norm_row.urn.split(":")[4]

    for step_idx, prop in enumerate(norm_propositions.itertuples()):
        prop_id = int(prop.id)
        baseline_manager.llm_client.set_context(
            urn_norma=norm_row.urn,
            id_proposicao=prop_id,
            mode=mode_value,
        )
        if mode == ModoAvaliacao.STEP_BY_STEP or step_idx == 0:
            initial_xml_path = xmls_dir / f"avulso_inicial_{prop_id}.xml"
            initial_txt_path = txts_dir / "proposicoes" / "txts" / f"avulso_inicial_{prop_id}.txt"
            input_xml = load_or_parse_xml(
                initial_xml_path,
                initial_txt_path,
                lexml_parser,
                tipo_norma=tipo_norma,
            )
        else:
            input_xml = current_xml

        approved_amendments = applicable_amendments_by_prop[prop.id]
        current_xml = baseline_manager.apply_amendments(
            initial_xml=input_xml,
            approved_amendments=approved_amendments,
        )
        print("=" * 100, "emendas aplicadas")

        if mode == ModoAvaliacao.STEP_BY_STEP:
            ref_xml_path = xmls_dir / f"autografo_{prop_id}.xml"
            ref_txt_path = txts_dir / "proposicoes" / "txts" / f"autografo_{prop_id}.txt"
            ref_xml = load_or_parse_xml(
                ref_xml_path,
                ref_txt_path,
                lexml_parser,
                tipo_norma=tipo_norma,
            )

            save_xml(current_xml, out_dir / mode_value / f"out_prop_{prop_id}.xml", xml_parser)
            save_xml(ref_xml, out_dir / mode_value / f"ref_prop_{prop_id}.xml", xml_parser)

            metrics = eval_pipeline.evaluate(current_xml, ref_xml)
            results.append(
                {
                    "mode": mode_value,
                    "urn_norma": norm_row.urn,
                    "id_proposicao": prop_id,
                    "step_idx": step_idx,
                    "applied_amendments_count": len(approved_amendments),
                    **metrics,
                }
            )

    if mode == ModoAvaliacao.END_TO_END:
        norm_slug = urn_to_slug(norm_row.urn)
        last_prop = norm_propositions.iloc[-1]
        last_prop_id = int(last_prop.id)

        ref_final_xml_path = xmls_dir / f"autografo_{last_prop_id}.xml"
        ref_final_txt_path = txts_dir / "proposicoes" / "txts" / f"autografo_{last_prop_id}.txt"
        ref_final_xml = load_or_parse_xml(
            ref_final_xml_path,
            ref_final_txt_path,
            lexml_parser,
            tipo_norma=tipo_norma,
        )

        save_xml(current_xml, out_dir / mode_value / f"out_autografo_final_{norm_slug}.xml", xml_parser)
        save_xml(ref_final_xml, out_dir / mode_value / f"ref_autografo_final_{norm_slug}.xml", xml_parser)

        final_metrics = eval_pipeline.evaluate(current_xml, ref_final_xml)
        results.append(
            {
                "mode": mode_value,
                "urn_norma": norm_row.urn,
                "id_proposicao": last_prop_id,
                "step_idx": len(norm_propositions) - 1,
                "applied_amendments_count": sum(
                    len(ams) for ams in applicable_amendments_by_prop.values()
                ),
                **final_metrics,
            }
        )

    return results


def main() -> None:
    data_dir = Path("../data")
    txts_dir = data_dir / "fake_txts"
    xmls_dir = data_dir / "fake_txts/proposicoes" / "xmls"
    out_dir = Path("../data/datasets/fake/baseline_results")
    dataset_dir = Path("datasets/fake/")
    metrics_path = out_dir / "baseline_metrics.parquet"

    normas = pd.read_parquet(data_dir / dataset_dir / "normas.parquet")
    proposicoes = pd.read_parquet(data_dir / dataset_dir / "proposicoes.parquet")
    emendas = pd.read_parquet(data_dir / dataset_dir / "emendas.parquet")
    relatorios = pd.read_parquet(data_dir / dataset_dir / "relatorios.parquet")

    # Carrega resultados anteriores para retomar de onde parou
    if metrics_path.exists():
        existing_df = pd.read_parquet(metrics_path)
        all_results = existing_df.to_dict(orient="records")
        # Considera concluída apenas a norma que já possui a etapa final END_TO_END salva
        processed_urns = set(
            existing_df[existing_df["mode"] == ModoAvaliacao.END_TO_END.value]["urn_norma"]
        )
        print(
            f"Checkpoint encontrado: {len(all_results)} registros carregados "
            f"({len(processed_urns)} norma(s) concluída(s))."
        )
    else:
        all_results = []
        processed_urns = set()

    # Ignora normas já concluídas no parquet
    normas = normas[~normas["urn"].isin(processed_urns)]
    if normas.empty:
        print("Todas as normas selecionadas já foram processadas.")
        if all_results:
            print(pd.DataFrame(all_results))
        return

    storage = SQLiteStorage(db_path=data_dir / "cache/llm_baseline.sqlite", run_id="teste")
    fake_client = FakeLLMClient(responses={}, storage=None)
    
    llm_client = fake_client

    lexml_parser = LexMLParserWrapper(
        jar_path=str(data_dir / "lexml/lexml-parser-projeto-lei-1.15.8-SNAPSHOT-onejar.jar"),
        java_path="java",
    )
    baseline_manager = BaselineManager(llm_client, lexml_parser)

    evaluation_pipeline = EvaluationPipeline(
        lexml_parser,
        [
            # BERTScoreEvaluator(lexml_parser, "BERTScore"),
            XMLEvaluator("xmldiff"),
            # LLMAsAJudgeEvaluator("LLM-as-a-judge", llm_client, lexml_parser),
        ],
    )

    xml_parser = etree.XMLParser(remove_blank_text=True, encoding="utf-8")

    for norm in normas.itertuples():
        norm_props = proposicoes[
            (proposicoes.urn_norma == norm.urn) & (proposicoes.tipo != "Veto")
        ].sort_values(by="data_apresentacao")

        if norm_props.empty:
            continue

        print(f"Processando norma: {norm.urn} ({len(norm_props)} etapa(s))")
        applicable_amendments_by_prop = {}
        for prop in norm_props.itertuples():
            llm_client.set_context(
                urn_norma=norm.urn,
                id_proposicao=int(prop.id),
                mode="deliberacao",
            )
            # Fase 1: Deliberação e leitura das emendas aprovadas (1x por proposição)
            applicable_amendments_by_prop[prop.id] = baseline_manager.get_applicable_amendments(
                proposition_id=prop.id,
                amendments_df=emendas,
                reports_df=relatorios,
                txts_dir=txts_dir,
            )
        print(applicable_amendments_by_prop)

        # Fase 2a: Avaliação isolada por etapa/proposição
        all_results.extend(
            evaluate_norm(
                norm_row=norm,
                norm_propositions=norm_props,
                applicable_amendments_by_prop=applicable_amendments_by_prop,
                baseline_manager=baseline_manager,
                lexml_parser=lexml_parser,
                eval_pipeline=evaluation_pipeline,
                txts_dir=txts_dir,
                xmls_dir=xmls_dir,
                out_dir=out_dir,
                xml_parser=xml_parser,
                mode=ModoAvaliacao.STEP_BY_STEP,
            )
        )

        # Fase 2b: Avaliação end-to-end até o último autógrafo parlamentar
        all_results.extend(
            evaluate_norm(
                norm_row=norm,
                norm_propositions=norm_props,
                applicable_amendments_by_prop=applicable_amendments_by_prop,
                baseline_manager=baseline_manager,
                lexml_parser=lexml_parser,
                eval_pipeline=evaluation_pipeline,
                txts_dir=txts_dir,
                xmls_dir=xmls_dir,
                out_dir=out_dir,
                xml_parser=xml_parser,
                mode=ModoAvaliacao.END_TO_END,
            )
        )

        # Checkpoint incremental ao final de cada norma
        results_df = save_metrics_df(all_results, metrics_path)

    if all_results:
        results_df = save_metrics_df(all_results, metrics_path)
        print(results_df)


if __name__ == "__main__":
    main()