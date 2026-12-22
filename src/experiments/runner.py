import json
from pathlib import Path
from typing import Any, Optional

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
) -> list[dict[str, Any]]:
    """
    Executa e avalia uma norma completa (STEP_BY_STEP ou END_TO_END) usando qualquer
    manager compatível com a interface (`get_applicable_amendments`, `apply_amendments`).
    """
    current_xml = None
    results: list[dict[str, Any]] = []
    mode_value = mode.value if hasattr(mode, "value") else str(mode)
    tipo_norma = norm_row.urn.split(":")[4]

    step_stats_accum: list[dict[str, Any]] = []

    for step_idx, prop in enumerate(norm_propositions.itertuples()):
        prop_id = int(prop.id)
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
        step_stats_accum.append(exec_stats)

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
                    "approach": approach_name,
                    "mode": mode_value,
                    "urn_norma": norm_row.urn,
                    "id_proposicao": prop_id,
                    "step_idx": step_idx,
                    "applied_amendments_count": len(approved_amendments),
                    "execution_stats": exec_stats,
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
        results.append(
            {
                "approach": approach_name,
                "mode": mode_value,
                "urn_norma": norm_row.urn,
                "id_proposicao": last_prop_id,
                "step_idx": len(norm_propositions) - 1,
                "applied_amendments_count": sum(
                    len(ams) for ams in applicable_amendments_by_prop.values()
                ),
                "execution_stats": step_stats_accum,
                **final_metrics,
            }
        )

    return results
