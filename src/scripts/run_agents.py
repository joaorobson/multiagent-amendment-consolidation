import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from experiments.agents import MultiAgentManager
from experiments.lexml import LexMLParserWrapper
from experiments.llm import FakeLLMClient, OpenAIClient
from experiments.runner import (
    build_evaluation_pipeline,
    build_judge_client,
    evaluate_norm,
    filter_complete_xml_norms,
    load_checkpoint,
    load_ignored_ids,
    save_metrics_df,
)
from experiments.utils import SQLiteStorage
from models import ModoAvaliacao


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Executa e avalia a arquitetura multiagente em LangGraph "
            "(Deliberação+Revisão, Compatibilização, Autocorreção XML, Renumeração e Validação LexML)."
        )
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Executa sobre o dataset sintético em data/datasets/fake usando FakeLLMClient.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("LLM_MODEL", "gpt-4.1"),
        help="Nome do modelo OpenAI-compatible (ignorado com --fake).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("OPENAI_BASE_URL"),
        help="Base URL opcional para provedores compatíveis com OpenAI (ex.: Gemini, OpenRouter, vLLM).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="multiagent_v1",
        help="Identificador do experimento no cache SQLite.",
    )
    parser.add_argument(
        "--urn",
        type=str,
        default=None,
        help="Filtra uma URN específica de norma (opcional).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita a quantidade máxima de normas processadas nesta execução.",
    )
    parser.add_argument(
        "--evaluators",
        type=str,
        default="xmldiff",
        help="Avaliadores separados por vírgula: xmldiff,bertscore,judge",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=os.environ.get("JUDGE_LLM_MODEL"),
        help="Modelo dedicado para LLM-as-a-Judge (ex.: gemini-2.5-pro; padrão: usa --model).",
    )
    parser.add_argument(
        "--judge-provider",
        type=str,
        choices=["auto", "openai", "gemini"],
        default=os.environ.get("JUDGE_LLM_PROVIDER", "auto"),
        help="Provedor do modelo juiz: auto (detecta gemini*), openai ou gemini.",
    )
    parser.add_argument(
        "--judge-base-url",
        type=str,
        default=os.environ.get("JUDGE_OPENAI_BASE_URL"),
        help="Base URL opcional para o modelo juiz OpenAI-compatible (padrão: usa --base-url).",
    )
    parser.add_argument(
        "--max-deliberation-retries",
        type=int,
        default=2,
        help="Máximo de ciclos Deliberador <-> Revisor por relatório.",
    )
    parser.add_argument(
        "--max-apply-retries",
        type=int,
        default=2,
        help="Máximo de retentativas do Agente Corretor para falhas de aplicação no XML.",
    )
    parser.add_argument(
        "--max-xml-revisions",
        type=int,
        default=2,
        help="Máximo de ciclos Validador LexML (--write-errors-to-file) <-> Agente Revisor Estrutural.",
    )
    parser.add_argument(
        "--no-renumbering",
        action="store_true",
        help="Desabilita o Agente Renumerador (útil para estudos de ablação).",
    )
    parser.add_argument(
        "--no-lexml-validation",
        action="store_true",
        help="Desabilita o loop de validação final contra o log do parser LexML (útil para ablação).",
    )
    parser.add_argument(
        "--xmls-dir",
        type=Path,
        default=None,
        help="Pasta de XMLs das proposições (padrão: data/proposicoes/xmls).",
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
        "--only-complete-xmls",
        action="store_true",
        help="Processa apenas normas cujas proposições restantes possuem ambos os XMLs em --xmls-dir.",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Ignora checkpoint anterior e reprocessa as normas selecionadas.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = PROJECT_ROOT / "data"

    if args.fake:
        txts_dir = data_dir / "fake_txts"
        xmls_dir = args.xmls_dir or (data_dir / "fake_txts" / "proposicoes" / "xmls")
        out_dir = data_dir / "datasets" / "fake" / "agents_results"
        dataset_dir = data_dir / "datasets" / "fake"
    else:
        txts_dir = data_dir
        xmls_dir = args.xmls_dir or (data_dir / "proposicoes" / "xmls")
        out_dir = data_dir / "lexml" / "agents_results" / args.run_id
        dataset_dir = data_dir / "datasets"

    metrics_path = out_dir / "agents_metrics.parquet"

    normas = pd.read_parquet(dataset_dir / "normas.parquet")
    proposicoes = pd.read_parquet(dataset_dir / "proposicoes.parquet")
    emendas = pd.read_parquet(dataset_dir / "emendas.parquet")
    relatorios = pd.read_parquet(dataset_dir / "relatorios.parquet")

    ignored_ids = load_ignored_ids(args.ignore_ids, args.ignore_file)
    if ignored_ids:
        before = len(proposicoes)
        proposicoes = proposicoes[~proposicoes["id"].isin(ignored_ids)]
        print(f"[Agentes] Ignorados {before - len(proposicoes)} registro(s) de proposição via ignore list.")

    if args.only_complete_xmls:
        normas = filter_complete_xml_norms(normas, proposicoes, xmls_dir)
        print(f"[Agentes] Normas elegíveis com XMLs completos em {xmls_dir}: {len(normas)}")

    if args.no_checkpoint:
        all_results, processed_urns = [], set()
    else:
        all_results, processed_urns = load_checkpoint(metrics_path)

    if args.urn:
        normas = normas[normas["urn"] == args.urn]

    normas = normas[~normas["urn"].isin(processed_urns)]
    if args.limit is not None:
        normas = normas.head(args.limit)

    if normas.empty:
        print("Todas as normas selecionadas já foram processadas.")
        if all_results:
            print(pd.DataFrame(all_results))
        return

    if args.fake:
        llm_client = FakeLLMClient(responses={}, storage=None)
    else:
        storage = SQLiteStorage(
            db_path=data_dir / "cache" / "llm_agents.sqlite",
            run_id=args.run_id,
        )
        llm_client = OpenAIClient(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=args.base_url,
            model=args.model,
            storage=storage,
        )

    lexml_parser = LexMLParserWrapper(
        jar_path=str(data_dir / "lexml" / "lexml-parser-projeto-lei-1.15.8-SNAPSHOT-onejar.jar"),
        java_path="java",
    )
    agents_manager = MultiAgentManager(
        llm_client,
        lexml_parser,
        max_deliberation_retries=args.max_deliberation_retries,
        max_apply_retries=args.max_apply_retries,
        max_xml_revisions=args.max_xml_revisions,
        enable_renumbering=not args.no_renumbering,
        enable_lexml_validation=not args.no_lexml_validation,
    )

    evaluator_names = [e.strip() for e in args.evaluators.split(",") if e.strip()]
    if not args.fake and args.judge_model:
        judge_storage = SQLiteStorage(
            db_path=data_dir / "cache" / "llm_judge.sqlite",
            run_id=f"{args.run_id}_agents_judge",
        )
        judge_client = build_judge_client(
            judge_model=args.judge_model,
            judge_provider=args.judge_provider,
            judge_base_url=args.judge_base_url,
            fallback_base_url=args.base_url,
            judge_storage=judge_storage,
            fallback_client=llm_client,
        )
    else:
        judge_client = llm_client

    evaluation_pipeline = build_evaluation_pipeline(lexml_parser, judge_client, evaluator_names)
    xml_parser = etree.XMLParser(remove_blank_text=True, encoding="utf-8")

    for norm in normas.itertuples():
        norm_props = proposicoes[
            (proposicoes.urn_norma == norm.urn) & (proposicoes.tipo != "Veto")
        ].sort_values(by="data_apresentacao")

        if norm_props.empty:
            continue

        print(f"\n[Agentes] Processando norma: {norm.urn} ({len(norm_props)} etapa(s))")
        applicable_amendments_by_prop = {}
        for prop in norm_props.itertuples():
            llm_client.set_context(
                urn_norma=norm.urn,
                id_proposicao=int(prop.id),
                mode="deliberacao",
            )
            applicable_amendments_by_prop[prop.id] = agents_manager.get_applicable_amendments(
                proposition_id=int(prop.id),
                amendments_df=emendas,
                reports_df=relatorios,
                txts_dir=txts_dir,
            )

        all_results.extend(
            evaluate_norm(
                norm_row=norm,
                norm_propositions=norm_props,
                applicable_amendments_by_prop=applicable_amendments_by_prop,
                manager=agents_manager,
                lexml_parser=lexml_parser,
                eval_pipeline=evaluation_pipeline,
                txts_dir=txts_dir,
                xmls_dir=xmls_dir,
                out_dir=out_dir,
                xml_parser=xml_parser,
                mode=ModoAvaliacao.STEP_BY_STEP,
                approach_name="multiagent",
            )
        )

        all_results.extend(
            evaluate_norm(
                norm_row=norm,
                norm_propositions=norm_props,
                applicable_amendments_by_prop=applicable_amendments_by_prop,
                manager=agents_manager,
                lexml_parser=lexml_parser,
                eval_pipeline=evaluation_pipeline,
                txts_dir=txts_dir,
                xmls_dir=xmls_dir,
                out_dir=out_dir,
                xml_parser=xml_parser,
                mode=ModoAvaliacao.END_TO_END,
                approach_name="multiagent",
            )
        )

        save_metrics_df(all_results, metrics_path)

    if all_results:
        results_df = save_metrics_df(all_results, metrics_path)
        print(f"\n[Agentes] Métricas salvas em: {metrics_path}")
        print(results_df[["mode", "urn_norma", "id_proposicao", "applied_amendments_count"]])


if __name__ == "__main__":
    main()
