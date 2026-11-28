import os
from pathlib import Path
import pandas as pd
from lxml import etree
import json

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


def urn_to_slug(urn: str) -> str:
    return urn.replace(":", "_").replace(";", "_").replace("/", "_")


def evaluate_norm(
    norm_row,
    norm_propositions: pd.DataFrame,
    applicable_amendments_by_prop: dict[int, list],
    baseline_manager: BaselineManager,
    lexml_parser: LexMLParserWrapper,
    eval_pipeline: EvaluationPipeline,
    txts_dir: Path,
    out_dir: Path,
    xml_parser: etree.XMLParser,
    mode: ModoAvaliacao = ModoAvaliacao.STEP_BY_STEP,
) -> list[dict]:
    current_xml = None
    results = []
    mode_value = mode.value if hasattr(mode, "value") else str(mode)

    for step_idx, prop in enumerate(norm_propositions.itertuples()):
        baseline_manager.llm_client.set_context(
            urn_norma=norm_row.urn,
            id_proposicao=int(prop.id),
            mode=mode_value,
        )
        if mode == ModoAvaliacao.STEP_BY_STEP or step_idx == 0:
            initial_txt_path = txts_dir / "proposicoes" / "txts" / f"avulso_inicial_{prop.id}.txt"
            initial_txt = initial_txt_path.read_text(encoding="utf-8")
            input_xml = lexml_parser.parse_texto(initial_txt, opcoes_extras=LEXML_OPTIONS)
        else:
            input_xml = current_xml

        approved_amendments = applicable_amendments_by_prop[prop.id]
        current_xml = baseline_manager.apply_amendments(
            initial_xml=input_xml,
            approved_amendments=approved_amendments,
        )
        print("="*100, 'emendas aplicadas')

        if mode == ModoAvaliacao.STEP_BY_STEP:
            ref_txt_path = txts_dir / "proposicoes" / "txts" / f"autografo_{prop.id}.txt"
            ref_txt = ref_txt_path.read_text(encoding="utf-8")
            ref_xml = lexml_parser.parse_texto(ref_txt, opcoes_extras=LEXML_OPTIONS)

            save_xml(current_xml, out_dir / mode_value / f"out_prop_{prop.id}.xml", xml_parser)
            save_xml(ref_xml, out_dir / mode_value / f"ref_prop_{prop.id}.xml", xml_parser)

            metrics = eval_pipeline.evaluate(current_xml, ref_xml)
            results.append(
                {
                    "mode": mode_value,
                    "urn_norma": norm_row.urn,
                    "id_proposicao": prop.id,
                    "step_idx": step_idx,
                    "applied_amendments_count": len(approved_amendments),
                    **metrics,
                }
            )

    if mode == ModoAvaliacao.END_TO_END:
        norm_slug = urn_to_slug(norm_row.urn)
        last_prop = norm_propositions.iloc[-1]
        ref_final_path = txts_dir / "proposicoes" / "txts" / f"autografo_{last_prop.id}.txt"

        ref_final_txt = ref_final_path.read_text(encoding="utf-8")
        ref_final_xml = lexml_parser.parse_texto(ref_final_txt, opcoes_extras=LEXML_OPTIONS)

        save_xml(current_xml, out_dir / mode_value / f"out_autografo_final_{norm_slug}.xml", xml_parser)
        save_xml(ref_final_xml, out_dir / mode_value / f"ref_autografo_final_{norm_slug}.xml", xml_parser)

        final_metrics = eval_pipeline.evaluate(current_xml, ref_final_xml)
        results.append(
            {
                "mode": mode_value,
                "urn_norma": norm_row.urn,
                "id_proposicao": int(last_prop.id),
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
    txts_dir = data_dir
    out_dir = Path("../data/lexml/baseline_results")
    dataset_dir = Path("datasets/")

    normas = pd.read_parquet(data_dir / dataset_dir / "normas.parquet")
    proposicoes = pd.read_parquet(data_dir / dataset_dir / "proposicoes.parquet")
    emendas = pd.read_parquet(data_dir / dataset_dir / "emendas.parquet")
    relatorios = pd.read_parquet(data_dir / dataset_dir / "relatorios.parquet")

    # Cliente LLM (substitua FakeLLMClient por cached_client na execução real)
    storage= SQLiteStorage(db_path=data_dir / "cache/llm_baseline.sqlite", run_id="teste")
    fake_client = FakeLLMClient(responses={}, storage=storage)
    raw_client = OpenAIClient(api_key=os.environ["OPENAI_API_KEY"], model="gpt-6-luna", storage=storage)
    # cached_client = SQLiteLLMCache(raw_client, db_path=data_dir / "cache/llm_baseline.sqlite")
    llm_client = raw_client

    lexml_parser = LexMLParserWrapper(
        jar_path=str(data_dir / "lexml/lexml-parser-projeto-lei-1.15.8-SNAPSHOT-onejar.jar"),
        java_path="java",
    )
    baseline_manager = BaselineManager(llm_client, lexml_parser)

    evaluation_pipeline = EvaluationPipeline(
        lexml_parser,
        [
            BERTScoreEvaluator(lexml_parser, "BERTScore"),
            XMLEvaluator("xmldiff"),
            LLMAsAJudgeEvaluator("LLM-as-a-judge", llm_client, lexml_parser),
        ],
    )

    xml_parser = etree.XMLParser(remove_blank_text=True, encoding="utf-8")
    all_results = []
    normas = normas[normas.urn == "urn:lex:br:federal:lei:2016-10-10;13347"]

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
                out_dir=out_dir,
                xml_parser=xml_parser,
                mode=ModoAvaliacao.END_TO_END,
            )
        )

    results_df = pd.DataFrame(all_results)
    out_dir.mkdir(parents=True, exist_ok=True)

    for col in results_df.columns:
        if results_df[col].dtype == "object":
            results_df[col] = results_df[col].apply(
                lambda x: json.dumps(x, default=str, ensure_ascii=False)
                if isinstance(x, (dict, list))
                else (str(x) if x is not None else None)
            )

    results_df.to_parquet(out_dir / "baseline_metrics.parquet", index=False)
    print(results_df)


if __name__ == "__main__":
    main()