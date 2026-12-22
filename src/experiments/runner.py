import contextlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd
from lxml import etree

from experiments.eval.llm_as_judge_evaluator import LLMAsAJudgeEvaluator
from experiments.eval.pipeline import EvaluationPipeline
from experiments.eval.xml_evaluator import XMLEvaluator
from experiments.lexml import LexMLParserWrapper
from models import ModoAvaliacao

LEXML_OPTIONS = ["--prof-epigrafe-opcional"]


def save_xml(xml_str: str, output_path: Path, parser: etree.XMLParser) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean = xml_str.strip()
    start = clean.find("<")
    if start > 0:
        clean = clean[start:]
    tree = etree.fromstring(clean.encode("utf-8"), parser=parser)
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
    tipo_norma: Optional[str] = None,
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


def resolve_default_xmls_dir(data_dir: Path, explicit_xmls_dir: Optional[Path] = None) -> Path:
    """Resolve a pasta de XMLs priorizando o caminho explícito, depois xmls e xmls_ajustados."""
    if explicit_xmls_dir is not None:
        return explicit_xmls_dir
    default_dir = data_dir / "proposicoes" / "xmls"
    if default_dir.exists() and any(default_dir.glob("*.xml")):
        return default_dir
    adjusted_dir = data_dir / "proposicoes" / "xmls_ajustados"
    if adjusted_dir.exists() and any(adjusted_dir.glob("*.xml")):
        return adjusted_dir
    return default_dir


def save_json(data: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def get_git_metadata(project_root: Path) -> dict[str, Any]:
    """Retorna commit atual e se há alterações não commitadas para reprodutibilidade."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=str(project_root),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


class _TeeStream:
    def __init__(self, primary: Any, log_file: Any) -> None:
        self._primary = primary
        self._log_file = log_file

    def write(self, data: str) -> int:
        written = self._primary.write(data)
        self._log_file.write(data)
        return written

    def flush(self) -> None:
        self._primary.flush()
        self._log_file.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._primary, name)


@contextlib.contextmanager
def tee_run_log(log_path: Path) -> Iterator[None]:
    """Espelha stdout e stderr para um arquivo run.log preservando a saída no terminal."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    with log_path.open("a", encoding="utf-8") as log_file:
        header = f"\n===== RUN START {datetime.now(timezone.utc).isoformat()} =====\n"
        log_file.write(header)
        log_file.flush()
        sys.stdout = _TeeStream(orig_stdout, log_file)
        sys.stderr = _TeeStream(orig_stderr, log_file)
        try:
            yield
        finally:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
            log_file.write(f"===== RUN END {datetime.now(timezone.utc).isoformat()} =====\n")
            log_file.flush()


def _empty_usage() -> dict[str, Any]:
    return {
        "calls_total": 0,
        "calls_ok": 0,
        "calls_failed": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "latency_ms": 0.0,
    }


def query_client_usage(
    client: Any,
    *,
    urn_norma: Optional[str] = None,
    id_proposicao: Optional[int] = None,
    mode: Optional[str] = None,
) -> dict[str, Any]:
    storage = getattr(client, "storage", None)
    if storage is None or not hasattr(storage, "get_usage_summary"):
        return _empty_usage()
    return storage.get_usage_summary(
        urn_norma=urn_norma,
        id_proposicao=id_proposicao,
        mode=mode,
    )


def load_ignored_ids(
    ignore_ids: Optional[str] = None,
    ignore_file: Optional[Path] = None,
) -> set[int]:
    """
    Carrega IDs de proposições a ignorar a partir de uma string separada por vírgula
    (ex.: '10061,10400') e/ou de um arquivo texto (um ID por linha; linhas com '#' são comentários).
    """
    ignored: set[int] = set()
    if ignore_ids:
        for token in ignore_ids.replace(";", ",").split(","):
            token = token.strip()
            if token:
                ignored.add(int(token))

    if ignore_file and ignore_file.exists():
        for line in ignore_file.read_text(encoding="utf-8").splitlines():
            clean = line.split("#", 1)[0].strip()
            if not clean:
                continue
            for token in clean.replace(";", ",").split(","):
                token = token.strip()
                if token:
                    ignored.add(int(token))

    return ignored


def filter_complete_xml_norms(
    normas: pd.DataFrame,
    proposicoes: pd.DataFrame,
    xmls_dir: Path,
) -> pd.DataFrame:
    """
    Retém apenas normas cujas proposições restantes (não-Veto) possuem ambos
    `avulso_inicial_<id>.xml` e `autografo_<id>.xml` presentes em `xmls_dir`.
    """
    valid_urns: set[str] = set()
    non_veto = proposicoes[proposicoes["tipo"] != "Veto"]
    for urn, grp in non_veto.groupby("urn_norma"):
        if grp.empty:
            continue
        all_ok = all(
            (xmls_dir / f"avulso_inicial_{int(pid)}.xml").exists()
            and (xmls_dir / f"autografo_{int(pid)}.xml").exists()
            for pid in grp["id"]
        )
        if all_ok:
            valid_urns.add(str(urn))
    return normas[normas["urn"].isin(valid_urns)]


def build_judge_client(
    *,
    judge_model: Optional[str],
    judge_provider: str = "auto",
    judge_base_url: Optional[str] = None,
    fallback_base_url: Optional[str] = None,
    judge_storage: Any = None,
    fallback_client: Any = None,
) -> Any:
    """
    Constrói o cliente dedicado de LLM-as-a-Judge (GeminiClient ou OpenAIClient).
    No modo `auto`, modelos iniciados com `gemini` (sem `--judge-base-url`) usam GeminiClient.
    """
    if not judge_model:
        return fallback_client

    provider = (judge_provider or "auto").strip().lower()
    use_gemini = provider == "gemini" or (
        provider == "auto"
        and judge_model.strip().lower().startswith("gemini")
        and not judge_base_url
    )

    if use_gemini:
        from experiments.llm import GeminiClient

        return GeminiClient(
            model=judge_model,
            api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
            storage=judge_storage,
        )

    from experiments.llm import OpenAIClient

    return OpenAIClient(
        api_key=os.environ.get("JUDGE_OPENAI_API_KEY") or os.environ["OPENAI_API_KEY"],
        base_url=judge_base_url or fallback_base_url,
        model=judge_model,
        storage=judge_storage,
    )


def build_evaluation_pipeline(
    lexml_parser: LexMLParserWrapper,
    llm_client: Any,
    evaluator_names: list[str],
) -> EvaluationPipeline:
    """Constrói o EvaluationPipeline conforme a lista de avaliadores solicitados."""
    evaluators = []
    normalized = [name.strip().lower() for name in evaluator_names if name.strip()]

    if "xmldiff" in normalized:
        evaluators.append(XMLEvaluator("xmldiff"))
    if "bertscore" in normalized:
        from experiments.eval.bert_score_evaluator import BERTScoreEvaluator

        evaluators.append(BERTScoreEvaluator(lexml_parser, "BERTScore", "amadeusai/modernJabuticaBERT-large-8k"))
    if "judge" in normalized or "llm-as-a-judge" in normalized:
        evaluators.append(LLMAsAJudgeEvaluator("LLM-as-a-judge", llm_client, lexml_parser))

    return EvaluationPipeline(lexml_parser, evaluators)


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


def load_checkpoint(metrics_path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    """Carrega checkpoint incremental existente (se houver) e retorna (registros, urns_concluidas)."""
    if not metrics_path.exists():
        return [], set()

    existing_df = pd.read_parquet(metrics_path)
    all_results = existing_df.to_dict(orient="records")
    processed_urns = set(
        existing_df[existing_df["mode"] == ModoAvaliacao.END_TO_END.value]["urn_norma"]
    )
    print(
        f"Checkpoint encontrado: {len(all_results)} registros carregados "
        f"({len(processed_urns)} norma(s) concluída(s))."
    )
    return all_results, processed_urns


def evaluate_norm(
    norm_row: Any,
    norm_propositions: pd.DataFrame,
    applicable_amendments_by_prop: dict[int, list],
    manager: Any,
    lexml_parser: LexMLParserWrapper,
    eval_pipeline: EvaluationPipeline,
    txts_dir: Path,
    xmls_dir: Path,
    out_dir: Path,
    xml_parser: etree.XMLParser,
    mode: ModoAvaliacao = ModoAvaliacao.STEP_BY_STEP,
    approach_name: str = "baseline",
    run_metadata: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """
    Executa e avalia uma norma completa (STEP_BY_STEP ou END_TO_END) usando qualquer
    manager compatível com a interface (`get_applicable_amendments`, `apply_amendments`).
    """
    current_xml = None
    results: list[dict[str, Any]] = []
    mode_value = mode.value if hasattr(mode, "value") else str(mode)
    tipo_norma = norm_row.urn.split(":")[4]

    meta = dict(run_metadata or {})
    meta.setdefault("run_id", getattr(getattr(manager.llm_client, "storage", None), "run_id", None))
    meta.setdefault("model", getattr(manager.llm_client, "model", type(manager.llm_client).__name__))

    judge_client = None
    for evaluator in eval_pipeline.evaluators:
        eval_client = getattr(evaluator, "llm_client", None)
        if eval_client is not None:
            judge_client = eval_client
            break
    meta.setdefault(
        "judge_model",
        getattr(judge_client, "model", None) if judge_client is not None else None,
    )

    delib_stats_by_prop = getattr(manager, "deliberation_stats_by_prop", {}) or {}
    step_stats_accum: list[dict[str, Any]] = []
    delib_stats_accum: list[dict[str, Any]] = []
    e2e_start = time.perf_counter()

    for step_idx, prop in enumerate(norm_propositions.itertuples()):
        prop_id = int(prop.id)
        step_start = time.perf_counter()
        manager.llm_client.set_context(
            urn_norma=norm_row.urn,
            id_proposicao=prop_id,
            mode=mode_value,
        )
        for evaluator in eval_pipeline.evaluators:
            eval_client = getattr(evaluator, "llm_client", None)
            if eval_client is not None and eval_client is not manager.llm_client:
                eval_client.set_context(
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
        current_xml = manager.apply_amendments(
            initial_xml=input_xml,
            approved_amendments=approved_amendments,
            tipo_norma=tipo_norma,
        )
        exec_stats = dict(getattr(manager, "last_execution_stats", {}) or {})
        prop_delib_stats = dict(delib_stats_by_prop.get(prop_id, {}) or {})
        if prop_delib_stats and "reports_processed" in prop_delib_stats:
            exec_stats["reports_processed"] = prop_delib_stats["reports_processed"]
        step_stats_accum.append(exec_stats)
        delib_stats_accum.append(prop_delib_stats)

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
            duration_s = round(time.perf_counter() - step_start, 3)

            llm_usage = query_client_usage(
                manager.llm_client,
                urn_norma=norm_row.urn,
                id_proposicao=prop_id,
                mode=mode_value,
            )
            delib_usage = query_client_usage(
                manager.llm_client,
                urn_norma=norm_row.urn,
                id_proposicao=prop_id,
                mode="deliberacao",
            )
            judge_usage = (
                query_client_usage(
                    judge_client,
                    urn_norma=norm_row.urn,
                    id_proposicao=prop_id,
                    mode=mode_value,
                )
                if judge_client is not None and judge_client is not manager.llm_client
                else _empty_usage()
            )

            results.append(
                {
                    "run_id": meta.get("run_id"),
                    "model": meta.get("model"),
                    "judge_model": meta.get("judge_model"),
                    "approach": approach_name,
                    "mode": mode_value,
                    "urn_norma": norm_row.urn,
                    "id_proposicao": prop_id,
                    "step_idx": step_idx,
                    "applied_amendments_count": len(approved_amendments),
                    "changes_extracted": int(exec_stats.get("changes_extracted", 0)),
                    "changes_applied": int(exec_stats.get("changes_applied", 0)),
                    "changes_failed": int(exec_stats.get("changes_failed", 0)),
                    "duration_seconds": duration_s,
                    "llm_calls": llm_usage["calls_total"],
                    "prompt_tokens": llm_usage["prompt_tokens"],
                    "completion_tokens": llm_usage["completion_tokens"],
                    "total_tokens": llm_usage["total_tokens"],
                    "llm_latency_ms": llm_usage["latency_ms"],
                    "delib_llm_calls": delib_usage["calls_total"],
                    "delib_prompt_tokens": delib_usage["prompt_tokens"],
                    "delib_completion_tokens": delib_usage["completion_tokens"],
                    "delib_total_tokens": delib_usage["total_tokens"],
                    "judge_llm_calls": judge_usage["calls_total"],
                    "judge_prompt_tokens": judge_usage["prompt_tokens"],
                    "judge_completion_tokens": judge_usage["completion_tokens"],
                    "judge_total_tokens": judge_usage["total_tokens"],
                    "deliberation_stats": prop_delib_stats,
                    "execution_stats": exec_stats,
                    "llm_usage": llm_usage,
                    "deliberation_llm_usage": delib_usage,
                    "judge_llm_usage": judge_usage,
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

        save_xml(
            current_xml,
            out_dir / mode_value / f"out_autografo_final_{norm_slug}.xml",
            xml_parser,
        )
        save_xml(
            ref_final_xml,
            out_dir / mode_value / f"ref_autografo_final_{norm_slug}.xml",
            xml_parser,
        )

        final_metrics = eval_pipeline.evaluate(current_xml, ref_final_xml)
        duration_s = round(time.perf_counter() - e2e_start, 3)

        llm_usage = query_client_usage(
            manager.llm_client,
            urn_norma=norm_row.urn,
            mode=mode_value,
        )
        delib_usage = query_client_usage(
            manager.llm_client,
            urn_norma=norm_row.urn,
            mode="deliberacao",
        )
        judge_usage = (
            query_client_usage(
                judge_client,
                urn_norma=norm_row.urn,
                mode=mode_value,
            )
            if judge_client is not None and judge_client is not manager.llm_client
            else _empty_usage()
        )

        results.append(
            {
                "run_id": meta.get("run_id"),
                "model": meta.get("model"),
                "judge_model": meta.get("judge_model"),
                "approach": approach_name,
                "mode": mode_value,
                "urn_norma": norm_row.urn,
                "id_proposicao": last_prop_id,
                "step_idx": len(norm_propositions) - 1,
                "applied_amendments_count": sum(
                    len(ams) for ams in applicable_amendments_by_prop.values()
                ),
                "changes_extracted": sum(int(s.get("changes_extracted", 0)) for s in step_stats_accum),
                "changes_applied": sum(int(s.get("changes_applied", 0)) for s in step_stats_accum),
                "changes_failed": sum(int(s.get("changes_failed", 0)) for s in step_stats_accum),
                "duration_seconds": duration_s,
                "llm_calls": llm_usage["calls_total"],
                "prompt_tokens": llm_usage["prompt_tokens"],
                "completion_tokens": llm_usage["completion_tokens"],
                "total_tokens": llm_usage["total_tokens"],
                "llm_latency_ms": llm_usage["latency_ms"],
                "delib_llm_calls": delib_usage["calls_total"],
                "delib_prompt_tokens": delib_usage["prompt_tokens"],
                "delib_completion_tokens": delib_usage["completion_tokens"],
                "delib_total_tokens": delib_usage["total_tokens"],
                "judge_llm_calls": judge_usage["calls_total"],
                "judge_prompt_tokens": judge_usage["prompt_tokens"],
                "judge_completion_tokens": judge_usage["completion_tokens"],
                "judge_total_tokens": judge_usage["total_tokens"],
                "deliberation_stats": delib_stats_accum,
                "execution_stats": step_stats_accum,
                "llm_usage": llm_usage,
                "deliberation_llm_usage": delib_usage,
                "judge_llm_usage": judge_usage,
                **final_metrics,
            }
        )

    return results
