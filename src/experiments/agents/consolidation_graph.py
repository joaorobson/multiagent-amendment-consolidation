from collections import defaultdict
import json
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from experiments.lexml import LexMLParserWrapper, LexMLTreeEditor
from experiments.llm import BaseLLMClient, FakeLLMClient
from experiments.llm.prompts import (
    SYSTEM_PROMPT_COMPATIBILIZADOR,
    SYSTEM_PROMPT_CORRETOR_XML_LEXML,
    SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA,
    SYSTEM_PROMPT_RENUMERADOR,
    SYSTEM_PROMPT_REVISOR_XML_LEXML,
)
from models import (
    AlteracaoDispositivo,
    AlteracaoEmendaRastreada,
    AlteracoesDispositivo,
    CorrecaoAlteracao,
    Emenda,
    ResultadoCompatibilizacao,
    ResultadoRenumeracao,
    RevisaoEstruturalLexML,
    StatusEmenda,
)

LEXML_OPTIONS = ["--prof-epigrafe-opcional"]


class ConsolidationState(TypedDict):
    current_xml: str
    tipo_norma: Optional[str]
    approved_amendments: list[Emenda]
    extracted_changes: list[AlteracaoEmendaRastreada]
    conflict_groups: dict[str, list[AlteracaoEmendaRastreada]]
    apply_queue: list[AlteracaoEmendaRastreada]
    apply_cursor: int
    current_item: Optional[AlteracaoEmendaRastreada]
    last_apply_error: Optional[dict[str, Any]]
    apply_retry_count: int
    max_apply_retries: int
    enable_renumbering: bool
    enable_lexml_validation: bool
    lexml_errors: list[str]
    best_xml: str
    best_error_count: int
    xml_revision_count: int
    max_xml_revisions: int
    stop_xml_revision: bool
    stats: dict[str, Any]
    audit_log: list[dict[str, Any]]


def _build_deliberation_note(amendment: Emenda) -> str:
    if (
        amendment.deliberacao
        and amendment.deliberacao.status == StatusEmenda.APROVADA_PARCIALMENTE
        and amendment.deliberacao.justificativa
    ):
        return amendment.deliberacao.justificativa
    if amendment.deliberacao and amendment.deliberacao.justificativa:
        return f"Aprovada integralmente. Observação do relator: {amendment.deliberacao.justificativa}"
    return "Aprovada integralmente"


def build_consolidation_graph(
    llm_client: BaseLLMClient,
    lexml_parser: LexMLParserWrapper,
):
    """
    Constrói o subgrafo LangGraph da Fase 2 (Consolidação e Revisão Estrutural LexML):

        START
          -> agente_extrator
          -> detector_conflitos
               -> (se há conflitos) agente_compatibilizador -> aplicador_lexml
               -> (sem conflitos) aplicador_lexml
          -> aplicador_lexml <-> agente_corretor (autocorreção de id_lexml / hierarquia / parse_articulacao)
          -> agente_renumerador (renumeração e coerência de remissões após todas as emendas)
          -> validador_lexml (--write-errors-to-file) <-> agente_revisor_xml (correção guiada pelo log do parser)
          -> END
    """
    tree_editor = LexMLTreeEditor(lexml_parser)

    # ------------------------------------------------------------------
    # Nó 1: Extrator e Classificador de Alterações por Emenda
    # ------------------------------------------------------------------
    def agente_extrator(state: ConsolidationState) -> dict[str, Any]:
        current_xml = state["current_xml"]
        extracted: list[AlteracaoEmendaRastreada] = []
        audit = list(state.get("audit_log", []))
        stats = dict(state.get("stats", {}))

        for amendment in state["approved_amendments"]:
            deliberation_note = _build_deliberation_note(amendment)
            if isinstance(llm_client, FakeLLMClient):
                user_prompt = str(amendment.numero)
            else:
                user_prompt = (
                    "Aplique a emenda abaixo sobre o XML do texto inicial, retornando as mudanças estruturadas.\n"
                    "<xml_texto_inicial>\n"
                    f"{current_xml}\n"
                    "</xml_texto_inicial>\n\n"
                    "<texto_emenda>\n"
                    f"{amendment.texto}\n"
                    "</texto_emenda>\n\n"
                    "<deliberacao>\n"
                    f"{deliberation_note}\n"
                    "</deliberacao>"
                )

            response: AlteracoesDispositivo = llm_client.call(
                SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA,
                user_prompt,
                response_format=AlteracoesDispositivo,
                metadata={
                    "etapa": "agent_extracao_alteracoes_emenda",
                    "id_relatorio": -1,
                    "id_emenda": int(amendment.id),
                },
            )

            for alt in response.mudancas:
                extracted.append(
                    AlteracaoEmendaRastreada(
                        id_emenda=int(amendment.id),
                        num_emenda=int(amendment.numero),
                        justificativa_relator=deliberation_note,
                        texto_emenda=amendment.texto or "",
                        alteracao=alt,
                    )
                )

            audit.append(
                {
                    "stage": "extrator",
                    "id_emenda": int(amendment.id),
                    "num_emenda": int(amendment.numero),
                    "changes_extracted": len(response.mudancas),
                }
            )

        stats["changes_extracted"] = len(extracted)
        return {
            "extracted_changes": extracted,
            "stats": stats,
            "audit_log": audit,
        }

    # ------------------------------------------------------------------
    # Nó 2: Detector Determinístico de Conflitos sobre o mesmo id_lexml
    # ------------------------------------------------------------------
    def detector_conflitos(state: ConsolidationState) -> dict[str, Any]:
        extracted = state["extracted_changes"]
        grouped: dict[str, list[AlteracaoEmendaRastreada]] = defaultdict(list)
        for item in extracted:
            key = (item.alteracao.id_lexml or "").strip()
            grouped[key].append(item)

        conflict_ids: set[str] = {
            target_id
            for target_id, items in grouped.items()
            if target_id and len({it.id_emenda for it in items}) > 1
        }

        conflict_groups = {tid: grouped[tid] for tid in grouped if tid in conflict_ids}
        non_conflicting = [
            item
            for item in extracted
            if (item.alteracao.id_lexml or "").strip() not in conflict_ids
        ]

        stats = dict(state.get("stats", {}))
        stats["conflicts_detected"] = len(conflict_groups)

        audit = list(state.get("audit_log", []))
        if conflict_groups:
            audit.append(
                {
                    "stage": "detector_conflitos",
                    "conflict_ids": list(conflict_groups.keys()),
                }
            )

        return {
            "conflict_groups": conflict_groups,
            "apply_queue": non_conflicting,
            "apply_cursor": 0,
            "current_item": None,
            "last_apply_error": None,
            "apply_retry_count": 0,
            "stats": stats,
            "audit_log": audit,
        }

    def route_after_conflict_detection(state: ConsolidationState) -> str:
        if state["conflict_groups"]:
            return "agente_compatibilizador"
        if state["apply_queue"]:
            return "aplicador_lexml"
        return "agente_renumerador"

    # ------------------------------------------------------------------
    # Nó 3: Agente Compatibilizador (acionado apenas quando há conflito)
    # ------------------------------------------------------------------
    def agente_compatibilizador(state: ConsolidationState) -> dict[str, Any]:
        current_xml = state["current_xml"]
        apply_queue = list(state["apply_queue"])
        stats = dict(state.get("stats", {}))
        audit = list(state.get("audit_log", []))
        resolved_count = 0

        for target_id, items in state["conflict_groups"].items():
            snippet = tree_editor.extract_device_snippet(current_xml, target_id) or (
                f"Dispositivo '{target_id}' não localizado diretamente no XML base."
            )
            competing_payload = [
                {
                    "num_emenda": it.num_emenda,
                    "justificativa_relator": it.justificativa_relator,
                    "alteracao": it.alteracao.model_dump(mode="json"),
                }
                for it in items
            ]

            user_prompt = (
                f"Compatibilize as alterações concorrentes sobre o dispositivo `{target_id}`.\n\n"
                "<dispositivo_atual_xml>\n"
                f"{snippet}\n"
                "</dispositivo_atual_xml>\n\n"
                "<alteracoes_concorrentes>\n"
                f"{json.dumps(competing_payload, ensure_ascii=False, indent=2)}\n"
                "</alteracoes_concorrentes>"
            )

            result: ResultadoCompatibilizacao = llm_client.call(
                SYSTEM_PROMPT_COMPATIBILIZADOR,
                user_prompt,
                response_format=ResultadoCompatibilizacao,
                metadata={
                    "etapa": f"agent_compatibilizacao_{target_id}",
                    "id_relatorio": -1,
                    "id_emenda": -1,
                },
            )

            merged_justificativa = " | ".join(
                f"Emenda {it.num_emenda}: {it.justificativa_relator}" for it in items
            )
            merged_text = "\n\n---\n\n".join(
                f"[Emenda {it.num_emenda}]\n{it.texto_emenda}" for it in items if it.texto_emenda
            )
            first_item = items[0]
            for consolidated_change in result.mudancas_consolidadas:
                apply_queue.append(
                    AlteracaoEmendaRastreada(
                        id_emenda=first_item.id_emenda,
                        num_emenda=first_item.num_emenda,
                        justificativa_relator=f"{result.justificativa_compatibilizacao} ({merged_justificativa})",
                        texto_emenda=merged_text,
                        alteracao=consolidated_change,
                    )
                )

            resolved_count += 1
            audit.append(
                {
                    "stage": "compatibilizador",
                    "id_lexml_alvo": target_id,
                    "emendas_envolvidas": [it.num_emenda for it in items],
                    "mudancas_resultantes": len(result.mudancas_consolidadas),
                    "justificativa": result.justificativa_compatibilizacao,
                }
            )

        stats["conflicts_resolved"] = resolved_count
        return {
            "apply_queue": apply_queue,
            "stats": stats,
            "audit_log": audit,
        }

    # ------------------------------------------------------------------
    # Nó 4: Aplicador Determinístico na Árvore LexML
    # ------------------------------------------------------------------
    def aplicador_lexml(state: ConsolidationState) -> dict[str, Any]:
        queue = list(state["apply_queue"])
        cursor = state["apply_cursor"]
        stats = dict(state.get("stats", {}))
        audit = list(state.get("audit_log", []))

        if cursor >= len(queue):
            return {
                "current_item": None,
                "last_apply_error": None,
            }

        item = state.get("current_item") or queue[cursor]
        retry_count = state.get("apply_retry_count", 0)
        res = tree_editor.apply_change(
            item.alteracao,
            state["current_xml"],
            strict_hierarchy=True,
        )

        if res.success:
            stats["changes_applied"] = stats.get("changes_applied", 0) + 1
            if retry_count > 0:
                stats["apply_retries_succeeded"] = stats.get("apply_retries_succeeded", 0) + 1
            audit.append(
                {
                    "stage": "aplicador_lexml",
                    "status": "ok",
                    "num_emenda": item.num_emenda,
                    "id_lexml": item.alteracao.id_lexml,
                    "tipo": item.alteracao.tipo.value,
                    "retries_used": retry_count,
                }
            )
            print(
                f"Sucesso [Agentes]: Emenda {item.num_emenda} -> "
                f"{item.alteracao.id_lexml} ({item.alteracao.tipo.value})"
                + (f" [corrigido após {retry_count} tentativa(s)]" if retry_count else "")
            )
            return {
                "current_xml": res.xml,
                "apply_cursor": cursor + 1,
                "current_item": None,
                "last_apply_error": None,
                "apply_retry_count": 0,
                "stats": stats,
                "audit_log": audit,
            }

        error_payload = {
            "error_code": res.error_code,
            "error_message": res.error_message,
            "candidate_ids": res.candidate_ids,
        }
        print(
            f"Aviso [Agentes XML]: Emenda {item.num_emenda} falhou "
            f"(tentativa {retry_count + 1}/{state['max_apply_retries'] + 1}): "
            f"{res.error_code} - {res.error_message}"
        )

        if retry_count < state["max_apply_retries"]:
            return {
                "current_item": item,
                "last_apply_error": error_payload,
                "stats": stats,
                "audit_log": audit,
            }

        # Esgotou retentativas: registra falha e avança para não bloquear a proposição
        stats["changes_failed"] = stats.get("changes_failed", 0) + 1
        audit.append(
            {
                "stage": "aplicador_lexml",
                "status": "failed",
                "num_emenda": item.num_emenda,
                "id_lexml": item.alteracao.id_lexml,
                "tipo": item.alteracao.tipo.value,
                "error": error_payload,
            }
        )
        return {
            "apply_cursor": cursor + 1,
            "current_item": None,
            "last_apply_error": None,
            "apply_retry_count": 0,
            "stats": stats,
            "audit_log": audit,
        }

    def route_after_apply(state: ConsolidationState) -> str:
        if state.get("last_apply_error") is not None:
            return "agente_corretor"
        if state["apply_cursor"] < len(state["apply_queue"]):
            return "aplicador_lexml"
        return "agente_renumerador"

    # ------------------------------------------------------------------
    # Nó 5: Agente Corretor de Falhas de Aplicação (id_lexml / hierarquia / rótulo)
    # ------------------------------------------------------------------
    def agente_corretor(state: ConsolidationState) -> dict[str, Any]:
        item = state["current_item"]
        error = state["last_apply_error"] or {}
        next_retry = state.get("apply_retry_count", 0) + 1
        queue = list(state["apply_queue"])
        cursor = state["apply_cursor"]
        stats = dict(state.get("stats", {}))
        audit = list(state.get("audit_log", []))

        assert item is not None
        valid_ids_hint = error.get("candidate_ids") or tree_editor.list_valid_ids(state["current_xml"])[:30]

        user_prompt = (
            "Corrija a operação estruturada abaixo que falhou ao ser aplicada na árvore XML LexML.\n\n"
            "<alteracao_com_erro>\n"
            f"{json.dumps(item.alteracao.model_dump(mode='json'), ensure_ascii=False, indent=2)}\n"
            "</alteracao_com_erro>\n\n"
            "<erro_parser_lexml>\n"
            f"Código: {error.get('error_code')}\n"
            f"Mensagem: {error.get('error_message')}\n"
            "</erro_parser_lexml>\n\n"
            "<ids_lexml_validos_proximos>\n"
            f"{json.dumps(valid_ids_hint, ensure_ascii=False)}\n"
            "</ids_lexml_validos_proximos>\n\n"
            "<texto_emenda>\n"
            f"{item.texto_emenda}\n"
            "</texto_emenda>\n\n"
            "<deliberacao>\n"
            f"{item.justificativa_relator}\n"
            "</deliberacao>\n\n"
            "<xml_atual>\n"
            f"{state['current_xml']}\n"
            "</xml_atual>"
        )

        correction: CorrecaoAlteracao = llm_client.call(
            SYSTEM_PROMPT_CORRETOR_XML_LEXML,
            user_prompt,
            response_format=CorrecaoAlteracao,
            metadata={
                "etapa": f"agent_correcao_xml_cursor_{cursor}_try_{next_retry}",
                "id_relatorio": -1,
                "id_emenda": int(item.id_emenda),
            },
        )

        stats["apply_retries_attempted"] = stats.get("apply_retries_attempted", 0) + 1
        audit.append(
            {
                "stage": "corretor_xml",
                "num_emenda": item.num_emenda,
                "retry": next_retry,
                "error_code": error.get("error_code"),
                "diagnostico": correction.diagnostico,
                "mudancas_corrigidas": len(correction.mudancas_corrigidas),
            }
        )

        if not correction.mudancas_corrigidas:
            stats["changes_failed"] = stats.get("changes_failed", 0) + 1
            return {
                "apply_cursor": cursor + 1,
                "current_item": None,
                "last_apply_error": None,
                "apply_retry_count": 0,
                "stats": stats,
                "audit_log": audit,
            }

        first_fixed = AlteracaoEmendaRastreada(
            id_emenda=item.id_emenda,
            num_emenda=item.num_emenda,
            justificativa_relator=item.justificativa_relator,
            texto_emenda=item.texto_emenda,
            alteracao=correction.mudancas_corrigidas[0],
        )

        # Se a correção desmembrou em múltiplas alterações, insere as adicionais na fila
        if len(correction.mudancas_corrigidas) > 1:
            extra_items = [
                AlteracaoEmendaRastreada(
                    id_emenda=item.id_emenda,
                    num_emenda=item.num_emenda,
                    justificativa_relator=item.justificativa_relator,
                    texto_emenda=item.texto_emenda,
                    alteracao=alt,
                )
                for alt in correction.mudancas_corrigidas[1:]
            ]
            queue = queue[: cursor + 1] + extra_items + queue[cursor + 1 :]

        return {
            "apply_queue": queue,
            "current_item": first_fixed,
            "last_apply_error": None,
            "apply_retry_count": next_retry,
            "stats": stats,
            "audit_log": audit,
        }

    # ------------------------------------------------------------------
    # Nó 6: Agente Renumerador (numeração e coerência de remissões)
    # ------------------------------------------------------------------
    def agente_renumerador(state: ConsolidationState) -> dict[str, Any]:
        stats = dict(state.get("stats", {}))
        audit = list(state.get("audit_log", []))
        current_xml = state["current_xml"]

        if not state.get("enable_renumbering", True) or stats.get("changes_applied", 0) == 0:
            return {"stats": stats, "audit_log": audit}

        applied_summary = [
            entry
            for entry in audit
            if entry.get("stage") == "aplicador_lexml" and entry.get("status") == "ok"
        ]

        user_prompt = (
            "Verifique a numeração dos dispositivos e a coerência das remissões internas "
            "no XML consolidado abaixo após a aplicação das emendas aprovadas.\n\n"
            "<alteracoes_aplicadas>\n"
            f"{json.dumps(applied_summary, ensure_ascii=False, indent=2)}\n"
            "</alteracoes_aplicadas>\n\n"
            "<xml_consolidado>\n"
            f"{current_xml}\n"
            "</xml_consolidado>"
        )

        renum: ResultadoRenumeracao = llm_client.call(
            SYSTEM_PROMPT_RENUMERADOR,
            user_prompt,
            response_format=ResultadoRenumeracao,
            metadata={
                "etapa": "agent_renumeracao",
                "id_relatorio": -1,
                "id_emenda": -1,
            },
        )

        applied_renum = 0
        if renum.precisa_ajuste and renum.mudancas:
            for change in renum.mudancas:
                res = tree_editor.apply_change(change, current_xml, strict_hierarchy=True)
                if res.success:
                    current_xml = res.xml
                    applied_renum += 1
                else:
                    print(f"Aviso [Renumerador]: {res.error_code} - {res.error_message}")

        stats["renumbering_triggered"] = bool(renum.precisa_ajuste)
        stats["renumbering_changes_applied"] = applied_renum
        audit.append(
            {
                "stage": "renumerador",
                "precisa_ajuste": renum.precisa_ajuste,
                "justificativa": renum.justificativa,
                "changes_proposed": len(renum.mudancas),
                "changes_applied": applied_renum,
            }
        )

        return {
            "current_xml": current_xml,
            "stats": stats,
            "audit_log": audit,
        }

    # ------------------------------------------------------------------
    # Nó 7: Validador Oficial LexML (--write-errors-to-file)
    # ------------------------------------------------------------------
    def validador_lexml(state: ConsolidationState) -> dict[str, Any]:
        stats = dict(state.get("stats", {}))
        audit = list(state.get("audit_log", []))
        current_xml = state["current_xml"]

        if not state.get("enable_lexml_validation", True):
            return {
                "lexml_errors": [],
                "best_xml": current_xml,
                "best_error_count": 0,
                "stop_xml_revision": True,
                "stats": stats,
                "audit_log": audit,
            }

        plain_text = tree_editor.xml_to_plain_text(current_xml)
        revision_idx = state.get("xml_revision_count", 0)

        try:
            validated_xml, erros = lexml_parser.parse_texto_com_erros(
                plain_text,
                tipo_norma=state.get("tipo_norma"),
                opcoes_extras=LEXML_OPTIONS,
            )
            validated_ok = bool(validated_xml and validated_xml.strip() and "<Artigo" in validated_xml)
        except Exception as exc:
            validated_xml = ""
            validated_ok = False
            erros = [f"ParserExecutionError: {exc}"]

        err_count = len(erros)
        best_xml = state.get("best_xml") or current_xml
        best_error_count = state.get("best_error_count", -1)

        if revision_idx == 0:
            stats["lexml_errors_initial"] = err_count
            best_error_count = err_count
            # Se 0 erros e o XML re-validado está íntegro, adota o XML oficial validado
            if err_count == 0 and validated_ok:
                best_xml = validated_xml
                current_xml = validated_xml
            else:
                best_xml = current_xml
        else:
            if err_count < best_error_count:
                best_error_count = err_count
                best_xml = validated_xml if (err_count == 0 and validated_ok) else current_xml
                if err_count == 0 and validated_ok:
                    current_xml = validated_xml
            else:
                # Proteção contra regressão: restaura o melhor XML conhecido
                current_xml = best_xml

        stats["lexml_errors_final"] = best_error_count
        stats["lexml_validation_runs"] = stats.get("lexml_validation_runs", 0) + 1

        audit.append(
            {
                "stage": "validador_lexml",
                "revision_idx": revision_idx,
                "error_count": err_count,
                "best_error_count": best_error_count,
                "errors_sample": erros[:5],
            }
        )

        # Se esgotou tentativas ou já zerou erros, garante que saia com best_xml
        if err_count == 0 or state.get("stop_xml_revision", False) or revision_idx >= state["max_xml_revisions"]:
            return {
                "current_xml": best_xml,
                "lexml_errors": erros,
                "best_xml": best_xml,
                "best_error_count": best_error_count,
                "stop_xml_revision": True,
                "stats": stats,
                "audit_log": audit,
            }

        return {
            "current_xml": current_xml,
            "lexml_errors": erros,
            "best_xml": best_xml,
            "best_error_count": best_error_count,
            "stats": stats,
            "audit_log": audit,
        }

    def route_after_validation(state: ConsolidationState) -> str:
        if state.get("stop_xml_revision", False):
            return END
        if not state.get("lexml_errors"):
            return END
        if state.get("xml_revision_count", 0) >= state["max_xml_revisions"]:
            return END
        return "agente_revisor_xml"

    # ------------------------------------------------------------------
    # Nó 8: Agente Revisor Estrutural LexML (guiado pelo log do parser)
    # ------------------------------------------------------------------
    def agente_revisor_xml(state: ConsolidationState) -> dict[str, Any]:
        next_rev = state.get("xml_revision_count", 0) + 1
        current_xml = state["current_xml"]
        erros = state.get("lexml_errors", [])
        stats = dict(state.get("stats", {}))
        audit = list(state.get("audit_log", []))

        plain_text = tree_editor.xml_to_plain_text(current_xml)
        erros_log = "\n\n".join(erros)

        user_prompt = (
            "O parser oficial do LexML reportou os erros de técnica legislativa e/ou validação "
            "de esquema XML abaixo para o documento consolidado. Corrija-os preservando integralmente "
            "o mérito normativo.\n\n"
            "<log_erros_parser_lexml>\n"
            f"{erros_log}\n"
            "</log_erros_parser_lexml>\n\n"
            "<xml_atual>\n"
            f"{current_xml}\n"
            "</xml_atual>\n\n"
            "<texto_legislativo_atual>\n"
            f"{plain_text}\n"
            "</texto_legislativo_atual>"
        )

        revisao: RevisaoEstruturalLexML = llm_client.call(
            SYSTEM_PROMPT_REVISOR_XML_LEXML,
            user_prompt,
            response_format=RevisaoEstruturalLexML,
            metadata={
                "etapa": f"agent_revisao_lexml_try_{next_rev}",
                "id_relatorio": -1,
                "id_emenda": -1,
            },
        )

        modified = False
        if revisao.mudancas:
            for change in revisao.mudancas:
                res = tree_editor.apply_change(change, current_xml, strict_hierarchy=False)
                if res.success:
                    current_xml = res.xml
                    modified = True
                else:
                    print(f"Aviso [Revisor LexML]: {res.error_code} - {res.error_message}")
        elif revisao.texto_corrigido and revisao.texto_corrigido.strip():
            try:
                reparsed_xml, _ = lexml_parser.parse_texto_com_erros(
                    revisao.texto_corrigido,
                    tipo_norma=state.get("tipo_norma"),
                    opcoes_extras=LEXML_OPTIONS,
                )
                if reparsed_xml and reparsed_xml.strip() and "<Artigo" in reparsed_xml:
                    current_xml = reparsed_xml
                    modified = True
            except Exception as exc:
                print(f"Aviso [Revisor LexML]: Falha ao reparsear texto_corrigido: {exc}")

        stats["xml_revisions_attempted"] = stats.get("xml_revisions_attempted", 0) + 1
        audit.append(
            {
                "stage": "revisor_lexml",
                "revision_idx": next_rev,
                "diagnostico": revisao.diagnostico,
                "surgical_changes": len(revisao.mudancas),
                "used_full_text": bool(revisao.texto_corrigido and not revisao.mudancas),
                "modified": modified,
            }
        )

        return {
            "current_xml": current_xml,
            "xml_revision_count": next_rev,
            "stop_xml_revision": not modified,
            "stats": stats,
            "audit_log": audit,
        }

    # ------------------------------------------------------------------
    # Montagem do Grafo LangGraph
    # ------------------------------------------------------------------
    graph = StateGraph(ConsolidationState)
    graph.add_node("agente_extrator", agente_extrator)
    graph.add_node("detector_conflitos", detector_conflitos)
    graph.add_node("agente_compatibilizador", agente_compatibilizador)
    graph.add_node("aplicador_lexml", aplicador_lexml)
    graph.add_node("agente_corretor", agente_corretor)
    graph.add_node("agente_renumerador", agente_renumerador)
    graph.add_node("validador_lexml", validador_lexml)
    graph.add_node("agente_revisor_xml", agente_revisor_xml)

    graph.add_edge(START, "agente_extrator")
    graph.add_edge("agente_extrator", "detector_conflitos")
    graph.add_conditional_edges(
        "detector_conflitos",
        route_after_conflict_detection,
        {
            "agente_compatibilizador": "agente_compatibilizador",
            "aplicador_lexml": "aplicador_lexml",
            "agente_renumerador": "agente_renumerador",
        },
    )
    graph.add_edge("agente_compatibilizador", "aplicador_lexml")
    graph.add_conditional_edges(
        "aplicador_lexml",
        route_after_apply,
        {
            "agente_corretor": "agente_corretor",
            "aplicador_lexml": "aplicador_lexml",
            "agente_renumerador": "agente_renumerador",
        },
    )
    graph.add_edge("agente_corretor", "aplicador_lexml")
    graph.add_edge("agente_renumerador", "validador_lexml")
    graph.add_conditional_edges(
        "validador_lexml",
        route_after_validation,
        {
            "agente_revisor_xml": "agente_revisor_xml",
            END: END,
        },
    )
    graph.add_edge("agente_revisor_xml", "validador_lexml")

    return graph.compile()
