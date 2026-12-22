from pathlib import Path
from typing import Any, Optional
import numpy as np
import pandas as pd

from experiments.agents.consolidation_graph import build_consolidation_graph
from experiments.agents.deliberation_graph import build_deliberation_graph
from experiments.lexml import LexMLParserWrapper, LexMLTreeEditor
from experiments.llm import BaseLLMClient
from experiments.llm.prompts import SYSTEM_PROMPT_EXTRACAO_ALTERACOES_VETO
from experiments.utils import AmendmentCatalog
from models import (
    AlteracoesDispositivo,
    DeliberacaoEmenda,
    Emenda,
    Relatorio,
    StatusEmenda,
    TipoAlteracao,
)


class MultiAgentManager:
    """
    Orquestrador da Arquitetura Multiagente em LangGraph.

    Expõe a mesma interface pública do `BaselineManager` (`get_applicable_amendments`
    e `apply_amendments`), permitindo comparação direta e justa no mesmo pipeline
    experimental (`STEP_BY_STEP` e `END_TO_END`, `xmldiff`, `BERTScore`, `LLM-as-a-Judge`).

    Diferenciais em relação à baseline linear:
      1. Fase 1 (`DeliberationGraph`): revisão auditada das deliberações extraídas
         do relatório (Agente Deliberador <-> Agente Revisor).
      2. Fase 2 (`ConsolidationGraph`):
         - Compatibilização condicional quando múltiplas emendas incidem sobre o mesmo `id_lexml`;
         - Autocorreção de falhas na árvore LexML (id inexistente, hierarquia ou rótulo) em loop;
         - Renumeração e verificação de remissões internas após aplicação de todas as emendas;
         - Validação fechada contra o log oficial do parser LexML (`--write-errors-to-file`)
           com ciclo iterativo de revisão estrutural e proteção contra regressão.
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        lexml_parser: LexMLParserWrapper,
        *,
        max_deliberation_retries: int = 2,
        max_apply_retries: int = 2,
        max_xml_revisions: int = 2,
        enable_renumbering: bool = True,
        enable_lexml_validation: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.lexml_parser = lexml_parser
        self.tree_editor = LexMLTreeEditor(lexml_parser)

        self.max_deliberation_retries = max_deliberation_retries
        self.max_apply_retries = max_apply_retries
        self.max_xml_revisions = max_xml_revisions
        self.enable_renumbering = enable_renumbering
        self.enable_lexml_validation = enable_lexml_validation

        self.deliberation_graph = build_deliberation_graph(llm_client)
        self.consolidation_graph = build_consolidation_graph(llm_client, lexml_parser)

        self.last_deliberation_stats: dict[str, Any] = {}
        self.deliberation_stats_by_prop: dict[int, dict[str, Any]] = {}
        self.deliberations_by_prop: dict[int, dict[str, Any]] = {}
        self.last_execution_stats: dict[str, Any] = {}
        self.last_audit_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Fase 1: Deliberação com Agente Revisor (LangGraph)
    # ------------------------------------------------------------------

    def get_applicable_amendments(
        self,
        proposition_id: int,
        amendments_df: pd.DataFrame,
        reports_df: pd.DataFrame,
        txts_dir: Path,
    ) -> list[Emenda]:
        prop_amendments_df = amendments_df[amendments_df.id_proposicao == proposition_id]
        catalog = AmendmentCatalog(prop_amendments_df)
        expected_numbers = catalog.expected_regular_numbers

        prop_reports = reports_df[
            reports_df.id_proposicao == proposition_id
        ].sort_values(by="data_apresentacao").copy()

        if not prop_reports.empty:
            prop_reports["data_apresentacao"] = pd.to_datetime(
                prop_reports["data_apresentacao"]
            ).dt.date

        prop_reports_models = [
            Relatorio(**item) for item in prop_reports.to_dict(orient="records")
        ]

        total_revisions = 0
        reports_processed = 0
        reports_missing_txt = 0
        delib_audit: list[dict[str, Any]] = []

        for report in prop_reports_models:
            report_path = txts_dir / "relatorios" / "txts" / f"relatorio_{report.id}.txt"
            if not report_path.exists():
                print(f"Aviso [Agentes]: Relatório não encontrado: {report_path}")
                reports_missing_txt += 1
                continue
            report.texto = report_path.read_text(encoding="utf-8")

            final_state = self.deliberation_graph.invoke(
                {
                    "report": report,
                    "expected_amendment_numbers": expected_numbers,
                    "deliberacoes": [],
                    "review_feedback": "",
                    "approved": False,
                    "attempt": 0,
                    "max_retries": self.max_deliberation_retries,
                    "revisions_count": 0,
                    "audit_log": [],
                }
            )
            total_revisions += final_state.get("revisions_count", 0)
            delib_audit.extend(final_state.get("audit_log", []))
            catalog.apply_report_deliberations(report, final_state.get("deliberacoes", []))
            reports_processed += 1

        approved = catalog.get_approved_amendments()
        loaded_amendments: list[Emenda] = []
        missing_amendments_txt: list[int] = []
        for amendment in approved:
            amendment_path = txts_dir / "emendas" / "txts" / f"emenda_{amendment.id}.txt"
            if not amendment_path.exists():
                print(f"Aviso [Agentes]: Texto da emenda não encontrado: {amendment_path}")
                missing_amendments_txt.append(int(amendment.id))
                continue
            amendment.texto = amendment_path.read_text(encoding="utf-8")
            loaded_amendments.append(amendment)

        delib_stats, deliberation_record = catalog.build_summary(
            proposition_id=int(proposition_id),
            reports_total=len(prop_reports_models),
            reports_processed=reports_processed,
            reports_missing_txt=reports_missing_txt,
            approved_amendments=approved,
            loaded_amendments=loaded_amendments,
            missing_amendments_txt=missing_amendments_txt,
            extra_stats={"deliberation_revisions": total_revisions},
        )
        self.last_deliberation_stats = delib_stats
        self.deliberation_stats_by_prop[int(proposition_id)] = delib_stats
        self.deliberations_by_prop[int(proposition_id)] = deliberation_record
        self.last_audit_log = delib_audit

        return loaded_amendments

    # ------------------------------------------------------------------
    # Fase 2: Consolidação, Compatibilização, Renumeração e Validação LexML
    # ------------------------------------------------------------------

    def apply_amendments(
        self,
        initial_xml: str,
        approved_amendments: list[Emenda],
        tipo_norma: Optional[str] = None,
    ) -> str:
        if not approved_amendments:
            self.last_execution_stats = {
                **self.last_deliberation_stats,
                "changes_extracted": 0,
                "changes_applied": 0,
                "changes_failed": 0,
            }
            return initial_xml

        # Limite de recursão dimensionado pela quantidade de emendas para suportar
        # proposições extensas sem estourar o default (25) do LangGraph.
        recursion_limit = max(120, len(approved_amendments) * 20 + 60)

        final_state = self.consolidation_graph.invoke(
            {
                "current_xml": initial_xml,
                "tipo_norma": tipo_norma,
                "approved_amendments": approved_amendments,
                "extracted_changes": [],
                "conflict_groups": {},
                "apply_queue": [],
                "apply_cursor": 0,
                "current_item": None,
                "last_apply_error": None,
                "apply_retry_count": 0,
                "max_apply_retries": self.max_apply_retries,
                "enable_renumbering": self.enable_renumbering,
                "enable_lexml_validation": self.enable_lexml_validation,
                "lexml_errors": [],
                "best_xml": initial_xml,
                "best_error_count": -1,
                "xml_revision_count": 0,
                "max_xml_revisions": self.max_xml_revisions,
                "stop_xml_revision": False,
                "stats": {},
                "audit_log": [],
            },
            config={"recursion_limit": recursion_limit},
        )

        self.last_execution_stats = {
            **self.last_deliberation_stats,
            **final_state.get("stats", {}),
        }
        self.last_audit_log = final_state.get("audit_log", [])
        return final_state["current_xml"]

    # ------------------------------------------------------------------
    # Suporte opcional a Mensagens de Veto Presidencial
    # ------------------------------------------------------------------

    def apply_veto(
        self,
        current_xml: str,
        veto_text: str,
        veto_id: int = -1,
    ) -> str:
        """Aplica supressões de uma Mensagem de Veto Presidencial sobre o XML atual."""
        user_prompt = (
            "Extraia todos os dispositivos vetados na Mensagem de Veto abaixo considerando o XML atual.\n"
            "<xml_atual>\n"
            f"{current_xml}\n"
            "</xml_atual>\n\n"
            "<mensagem_veto>\n"
            f"{veto_text}\n"
            "</mensagem_veto>"
        )
        response: AlteracoesDispositivo = self.llm_client.call(
            SYSTEM_PROMPT_EXTRACAO_ALTERACOES_VETO,
            user_prompt,
            response_format=AlteracoesDispositivo,
            metadata={
                "etapa": "agent_extracao_alteracoes_veto",
                "id_relatorio": -1,
                "id_emenda": int(veto_id),
            },
        )
        updated_xml = current_xml
        for change in response.mudancas:
            if change.tipo != TipoAlteracao.SUPRESSIVA:
                continue
            res = self.tree_editor.apply_change(change, updated_xml, strict_hierarchy=False)
            if res.success:
                updated_xml = res.xml
        return updated_xml
