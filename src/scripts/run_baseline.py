import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from experiments.baseline import BaselineManager
from experiments.lexml import LexMLParserWrapper
from experiments.llm import FakeLLMClient, OpenAIClient
from experiments.runner import (
    build_evaluation_pipeline,
    build_judge_client,
    evaluate_norm,
    filter_complete_xml_norms,
    get_git_metadata,
    load_checkpoint,
    load_ignored_ids,
    query_client_usage,
    resolve_default_xmls_dir,
    save_json,
    save_metrics_df,
    tee_run_log,
)
from experiments.utils import SQLiteStorage
from models import ModoAvaliacao


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa e avalia a baseline estruturada linear (STEP_BY_STEP e END_TO_END)."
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
        default="baseline_v1",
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
        "--xmls-dir",
        type=Path,
        default=None,
        help="Pasta de XMLs das proposições (padrão: detecta data/proposicoes/xmls ou xmls_ajustados).",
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
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Interrompe imediatamente na primeira norma que falhar (padrão: registra o erro e continua).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = PROJECT_ROOT / "data"

    if args.fake:
        txts_dir = data_dir / "fake_txts"
        xmls_dir = args.xmls_dir or (data_dir / "fake_txts" / "proposicoes" / "xmls")
        out_dir = data_dir / "datasets" / "fake" / "baseline_results"
        dataset_dir = data_dir / "datasets" / "fake"
    else:
        txts_dir = data_dir
        xmls_dir = resolve_default_xmls_dir(data_dir, args.xmls_dir)
        out_dir = data_dir / "lexml" / "baseline_results" / args.run_id
        dataset_dir = data_dir / "datasets"

    metrics_path = out_dir / "baseline_metrics.parquet"
    config_path = out_dir / "run_config.json"
    deliberations_path = out_dir / "deliberations.json"
    log_path = out_dir / "run.log"

    with tee_run_log(log_path):
        print(f"[Baseline] run_id={args.run_id} | xmls_dir={xmls_dir} | out_dir={out_dir}")

        normas = pd.read_parquet(dataset_dir / "normas.parquet")
        proposicoes = pd.read_parquet(dataset_dir / "proposicoes.parquet")
        emendas = pd.read_parquet(dataset_dir / "emendas.parquet")
        relatorios = pd.read_parquet(dataset_dir / "relatorios.parquet")

        ignored_ids = load_ignored_ids(args.ignore_ids, args.ignore_file)
        if ignored_ids:
            before = len(proposicoes)
            proposicoes = proposicoes[~proposicoes["id"].isin(ignored_ids)]
            print(f"[Baseline] Ignorados {before - len(proposicoes)} registro(s) de proposição via ignore list.")

        if args.only_complete_xmls:
            normas = filter_complete_xml_norms(normas, proposicoes, xmls_dir)
            print(f"[Baseline] Normas elegíveis com XMLs completos em {xmls_dir}: {len(normas)}")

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
                db_path=data_dir / "cache" / "llm_baseline.sqlite",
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
        baseline_manager = BaselineManager(llm_client, lexml_parser)

        evaluator_names = [e.strip() for e in args.evaluators.split(",") if e.strip()]
        if not args.fake and args.judge_model:
            judge_storage = SQLiteStorage(
                db_path=data_dir / "cache" / "llm_judge.sqlite",
                run_id=f"{args.run_id}_baseline_judge",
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

        effective_model = "FakeLLMClient" if args.fake else args.model
        effective_judge_model = (
            (args.judge_model or effective_model)
            if any(e.lower() in ("judge", "llm-as-a-judge") for e in evaluator_names)
            else None
        )
        run_metadata = {
            "run_id": args.run_id,
            "model": effective_model,
            "judge_model": effective_judge_model,
        }

        deliberations_log: dict[str, Any] = {}
        if deliberations_path.exists() and not args.no_checkpoint:
            try:
                deliberations_log = json.loads(deliberations_path.read_text(encoding="utf-8"))
            except Exception:
                deliberations_log = {}

        run_config: dict[str, Any] = {
            "run_id": args.run_id,
            "approach": "baseline",
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "finished_at_utc": None,
            **get_git_metadata(PROJECT_ROOT),
            "fake": bool(args.fake),
            "model": effective_model,
            "base_url": args.base_url,
            "temperature": getattr(llm_client, "temperature", None),
            "seed": getattr(llm_client, "seed", None),
            "judge_model": effective_judge_model,
            "judge_base_url": args.judge_base_url or args.base_url,
            "evaluators": evaluator_names,
            "xmls_dir": str(xmls_dir),
            "only_complete_xmls": bool(args.only_complete_xmls),
            "ignored_ids": sorted(ignored_ids),
            "urn_filter": args.urn,
            "limit": args.limit,
            "norms_selected": [str(u) for u in normas["urn"].tolist()],
            "norms_succeeded": [],
            "norms_failed": [],
        }
        save_json(run_config, config_path)

        for norm in normas.itertuples():
            norm_props = proposicoes[
                (proposicoes.urn_norma == norm.urn) & (proposicoes.tipo != "Veto")
            ].sort_values(by="data_apresentacao")

            if norm_props.empty:
                continue

            print(f"\n[Baseline] Processando norma: {norm.urn} ({len(norm_props)} etapa(s))")
            try:
                applicable_amendments_by_prop = {}
                norm_delib_record: dict[str, Any] = {}
                for prop in norm_props.itertuples():
                    prop_id = int(prop.id)
                    llm_client.set_context(
                        urn_norma=norm.urn,
                        id_proposicao=prop_id,
                        mode="deliberacao",
                    )
                    applicable_amendments_by_prop[prop.id] = baseline_manager.get_applicable_amendments(
                        proposition_id=prop_id,
                        amendments_df=emendas,
                        reports_df=relatorios,
                        txts_dir=txts_dir,
                    )
                    norm_delib_record[str(prop_id)] = baseline_manager.deliberations_by_prop.get(
                        prop_id, {}
                    )

                deliberations_log[str(norm.urn)] = norm_delib_record
                save_json(deliberations_log, deliberations_path)

                step_results = evaluate_norm(
                    norm_row=norm,
                    norm_propositions=norm_props,
                    applicable_amendments_by_prop=applicable_amendments_by_prop,
                    manager=baseline_manager,
                    lexml_parser=lexml_parser,
                    eval_pipeline=evaluation_pipeline,
                    txts_dir=txts_dir,
                    xmls_dir=xmls_dir,
                    out_dir=out_dir,
                    xml_parser=xml_parser,
                    mode=ModoAvaliacao.STEP_BY_STEP,
                    approach_name="baseline",
                    run_metadata=run_metadata,
                )

                e2e_results = evaluate_norm(
                    norm_row=norm,
                    norm_propositions=norm_props,
                    applicable_amendments_by_prop=applicable_amendments_by_prop,
                    manager=baseline_manager,
                    lexml_parser=lexml_parser,
                    eval_pipeline=evaluation_pipeline,
                    txts_dir=txts_dir,
                    xmls_dir=xmls_dir,
                    out_dir=out_dir,
                    xml_parser=xml_parser,
                    mode=ModoAvaliacao.END_TO_END,
                    approach_name="baseline",
                    run_metadata=run_metadata,
                )

                all_results.extend(step_results)
                all_results.extend(e2e_results)
                save_metrics_df(all_results, metrics_path)

                run_config["norms_succeeded"].append(str(norm.urn))
                run_config["overall_llm_usage"] = query_client_usage(llm_client)
                if judge_client is not llm_client:
                    run_config["overall_judge_usage"] = query_client_usage(judge_client)
                save_json(run_config, config_path)

            except Exception as exc:
                err_info = {
                    "urn_norma": str(norm.urn),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                run_config["norms_failed"].append(err_info)
                save_json(run_config, config_path)
                print(f"[Baseline] ERRO na norma {norm.urn}: {type(exc).__name__}: {exc}")
                if args.fail_fast:
                    run_config["status"] = "failed"
                    run_config["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
                    save_json(run_config, config_path)
                    raise

        run_config["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        run_config["status"] = (
            "completed_with_errors" if run_config["norms_failed"] else "completed"
        )
        run_config["overall_llm_usage"] = query_client_usage(llm_client)
        if judge_client is not llm_client:
            run_config["overall_judge_usage"] = query_client_usage(judge_client)
        save_json(run_config, config_path)

        if all_results:
            results_df = save_metrics_df(all_results, metrics_path)
            print(f"\n[Baseline] Métricas salvas em: {metrics_path}")
            print(f"[Baseline] Configuração salva em: {config_path}")
            print(f"[Baseline] Deliberações salvas em: {deliberations_path}")
            print(
                results_df[
                    [
                        "mode",
                        "urn_norma",
                        "id_proposicao",
                        "applied_amendments_count",
                        "changes_applied",
                        "changes_failed",
                        "total_tokens",
                        "duration_seconds",
                    ]
                ]
            )


if __name__ == "__main__":
    main()
