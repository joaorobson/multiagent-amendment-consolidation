import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from experiments.llm import BaseLLMClient
from experiments.llm.prompts import (
    SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO,
    SYSTEM_PROMPT_REVISOR_DELIBERACAO,
)
from models import (
    DeliberacaoEmenda,
    DeliberacoesEmenda,
    Relatorio,
    RevisaoDeliberacao,
    StatusEmenda,
)


class DeliberationState(TypedDict):
    report: Relatorio
    expected_amendment_numbers: list[int]
    deliberacoes: list[DeliberacaoEmenda]
    review_feedback: str
    approved: bool
    attempt: int
    max_retries: int
    revisions_count: int
    audit_log: list[dict[str, Any]]


def _deterministic_deliberation_checks(
    report_text: str,
    expected_numbers: list[int],
    deliberacoes: list[DeliberacaoEmenda],
) -> list[str]:
    """Checagens determinísticas rápidas para subsidiar o Agente Revisor."""
    issues: list[str] = []
    extracted_nums = [d.num_emenda for d in deliberacoes]

    # 1. Duplicidades
    seen: set[int] = set()
    duplicates: list[int] = []
    for n in extracted_nums:
        if n in seen and n not in duplicates:
            duplicates.append(n)
        seen.add(n)
    if duplicates:
        issues.append(f"Números de emenda duplicados na extração: {duplicates}.")

    # 2. Emendas conhecidas cujo número aparece explicitamente no texto do relatório mas faltam na saída
    missing_mentioned: list[int] = []
    for num in expected_numbers:
        if num in seen:
            continue
        pattern = rf"(?i)(?:emenda(?:s)?\s*(?:n[º°.]*\s*)?[^\n.;]{{0,30}}\b{num}\b)"
        if re.search(pattern, report_text):
            missing_mentioned.append(num)
    if missing_mentioned:
        issues.append(
            f"Emendas conhecidas aparentemente citadas no relatório mas ausentes na extração: {missing_mentioned}."
        )

    # 3. Aprovações parciais sem justificativa útil
    partial_no_just = [
        d.num_emenda
        for d in deliberacoes
        if d.status == StatusEmenda.APROVADA_PARCIALMENTE
        and (not d.justificativa or len(d.justificativa.strip()) < 15)
    ]
    if partial_no_just:
        issues.append(
            f"Emendas marcadas como 'Aprovada parcialmente' sem detalhamento do que foi acatado/rejeitado: {partial_no_just}."
        )

    return issues


def build_deliberation_graph(llm_client: BaseLLMClient):
    """
    Constrói o subgrafo LangGraph da Fase 1 (Deliberação e Revisão):

        START -> agente_deliberador -> agente_revisor -> (agente_deliberador | END)
    """

    def agente_deliberador(state: DeliberationState) -> dict[str, Any]:
        report = state["report"]
        attempt = state["attempt"] + 1
        feedback = state.get("review_feedback", "").strip()
        expected = sorted(state.get("expected_amendment_numbers", []))

        feedback_block = ""
        if feedback:
            feedback_block = (
                "\n\n<feedback_revisor>\n"
                f"{feedback}\n"
                "Corrija integralmente os pontos apontados acima.\n"
                "</feedback_revisor>"
            )

        expected_hint = (
            f"\n<emendas_cadastradas_na_proposicao>{expected}</emendas_cadastradas_na_proposicao>"
            if expected
            else ""
        )

        user_prompt = (
            "Extraia a deliberação final de todas as emendas contidas no relatório legislativo abaixo:"
            f"{expected_hint}\n\n"
            "<relatorio>\n"
            f"{report.texto}\n"
            "</relatorio>"
            f"{feedback_block}"
        )

        etapa = (
            "agent_deliberacao_relatorio"
            if attempt == 1
            else f"agent_deliberacao_relatorio_retry_{attempt}"
        )

        response: DeliberacoesEmenda = llm_client.call(
            SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO,
            user_prompt,
            response_format=DeliberacoesEmenda,
            metadata={
                "etapa": etapa,
                "id_relatorio": int(report.id),
                "id_emenda": -1,
            },
        )

        deliberacoes = sorted(response.deliberacoes, key=lambda d: d.num_emenda)
        audit = list(state.get("audit_log", []))
        audit.append(
            {
                "stage": "deliberador",
                "id_relatorio": int(report.id),
                "attempt": attempt,
                "extracted_count": len(deliberacoes),
            }
        )
        return {
            "deliberacoes": deliberacoes,
            "attempt": attempt,
            "audit_log": audit,
        }

    def agente_revisor(state: DeliberationState) -> dict[str, Any]:
        report = state["report"]
        deliberacoes = state["deliberacoes"]
        expected = sorted(state.get("expected_amendment_numbers", []))
        attempt = state["attempt"]

        det_issues = _deterministic_deliberation_checks(
            report.texto or "",
            expected,
            deliberacoes,
        )

        extracted_json = json.dumps(
            [d.model_dump(mode="json") for d in deliberacoes],
            ensure_ascii=False,
            indent=2,
        )
        issues_block = (
            "\n".join(f"- {issue}" for issue in det_issues)
            if det_issues
            else "Nenhuma inconsistência estrutural detectada automaticamente."
        )

        user_prompt = (
            "Audite a extração de deliberações abaixo confrontando-a com o relatório original.\n\n"
            f"<emendas_cadastradas_na_proposicao>{expected}</emendas_cadastradas_na_proposicao>\n\n"
            "<checagens_automaticas>\n"
            f"{issues_block}\n"
            "</checagens_automaticas>\n\n"
            "<deliberacoes_extraidas>\n"
            f"{extracted_json}\n"
            "</deliberacoes_extraidas>\n\n"
            "<relatorio>\n"
            f"{report.texto}\n"
            "</relatorio>"
        )

        review: RevisaoDeliberacao = llm_client.call(
            SYSTEM_PROMPT_REVISOR_DELIBERACAO,
            user_prompt,
            response_format=RevisaoDeliberacao,
            metadata={
                "etapa": f"agent_revisao_deliberacao_try_{attempt}",
                "id_relatorio": int(report.id),
                "id_emenda": -1,
            },
        )

        revisions_count = state.get("revisions_count", 0)
        final_deliberacoes = deliberacoes
        approved = review.aprovado

        if not review.aprovado:
            revisions_count += 1
            if review.deliberacoes_corrigidas:
                # O próprio revisor já devolveu a lista completa corrigida:
                # adota imediatamente para evitar volta redundante ao deliberador.
                final_deliberacoes = sorted(
                    review.deliberacoes_corrigidas, key=lambda d: d.num_emenda
                )
                approved = True

        audit = list(state.get("audit_log", []))
        audit.append(
            {
                "stage": "revisor_deliberacao",
                "id_relatorio": int(report.id),
                "attempt": attempt,
                "aprovado_original": review.aprovado,
                "corrigido_direto": bool(review.deliberacoes_corrigidas),
                "deterministic_issues": det_issues,
                "observacoes": review.observacoes,
            }
        )

        return {
            "deliberacoes": final_deliberacoes,
            "approved": approved,
            "review_feedback": review.observacoes,
            "revisions_count": revisions_count,
            "audit_log": audit,
        }

    def route_after_review(state: DeliberationState) -> str:
        if state["approved"]:
            return END
        if state["attempt"] >= state["max_retries"]:
            return END
        return "agente_deliberador"

    graph = StateGraph(DeliberationState)
    graph.add_node("agente_deliberador", agente_deliberador)
    graph.add_node("agente_revisor", agente_revisor)

    graph.add_edge(START, "agente_deliberador")
    graph.add_edge("agente_deliberador", "agente_revisor")
    graph.add_conditional_edges(
        "agente_revisor",
        route_after_review,
        {
            "agente_deliberador": "agente_deliberador",
            END: END,
        },
    )
    return graph.compile()
