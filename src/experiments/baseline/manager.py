from pathlib import Path
from typing import Any, Optional
import pandas as pd

from experiments.lexml import LexMLTreeEditor
from experiments.llm import FakeLLMClient
from experiments.llm.prompts import (
    SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA,
    SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO,
    SYSTEM_PROMPT_EXTRACAO_ALTERACOES_VETO
)
from experiments.utils import AmendmentCatalog
from models import (
    DeliberacaoEmenda,
    DeliberacoesEmenda,
    Emenda,
    AlteracaoDispositivo,
    AlteracoesDispositivo,
    StatusEmenda,
    Relatorio
)


class BaselineManager:
    def __init__(self, llm_client, lexml_parser):
        self.llm_client = llm_client
        self.lexml_parser = lexml_parser
        self.tree_editor = LexMLTreeEditor(lexml_parser)
        self.last_deliberation_stats: dict[str, Any] = {}
        self.deliberation_stats_by_prop: dict[int, dict[str, Any]] = {}
        self.deliberations_by_prop: dict[int, dict[str, Any]] = {}
        self.last_execution_stats: dict[str, Any] = {}
        self._last_change_applied: bool = False
        self._last_change_error: Optional[str] = None

    # ------------------------------------------------------------------
    # Orquestração por fase (Fase 1: Deliberação | Fase 2: Consolidação)
    # ------------------------------------------------------------------

    def get_applicable_amendments(
        self,
        proposition_id: int,
        amendments_df: pd.DataFrame,
        reports_df: pd.DataFrame,
        txts_dir: Path,
    ) -> list[Emenda]:
        """
        Fase 1: Extrai deliberações dos relatórios de uma proposição e retorna
        as emendas aprovadas com texto e deliberação preenchidos.
        """
        prop_amendments_df = amendments_df[amendments_df.id_proposicao == proposition_id]
        catalog = AmendmentCatalog(prop_amendments_df)

        prop_reports = reports_df[
            reports_df.id_proposicao == proposition_id
        ].sort_values(by="data_apresentacao").copy()

        if not prop_reports.empty:
            prop_reports["data_apresentacao"] = pd.to_datetime(
                prop_reports["data_apresentacao"]
            ).dt.date

        prop_reports_models = [Relatorio(**item) for item in prop_reports.to_dict(orient="records")]
        reports_processed = 0
        reports_missing_txt = 0
        for report in prop_reports_models:
            report_path = txts_dir / "relatorios" / "txts" / f"relatorio_{report.id}.txt"
            if not report_path.exists():
                print(f"Aviso [Baseline]: Relatório não encontrado: {report_path}")
                reports_missing_txt += 1
                continue
            report.texto = report_path.read_text(encoding="utf-8")
            extracted_delibs = self.get_amendments_deliberations(report)
            catalog.apply_report_deliberations(report, extracted_delibs)
            reports_processed += 1

        approved_amendments = catalog.get_approved_amendments()
        loaded_amendments: list[Emenda] = []
        missing_amendments_txt: list[int] = []
        for amendment in approved_amendments:
            amendment_path = txts_dir / "emendas" / "txts" / f"emenda_{amendment.id}.txt"
            if not amendment_path.exists():
                print(f"Aviso [Baseline]: Texto da emenda não encontrado: {amendment_path}")
                missing_amendments_txt.append(int(amendment.id))
                continue
            amendment.texto = amendment_path.read_text(encoding="utf-8")
            loaded_amendments.append(amendment)

        delib_stats, deliberation_record = catalog.build_summary(
            proposition_id=int(proposition_id),
            reports_total=len(prop_reports_models),
            reports_processed=reports_processed,
            reports_missing_txt=reports_missing_txt,
            approved_amendments=approved_amendments,
            loaded_amendments=loaded_amendments,
            missing_amendments_txt=missing_amendments_txt,
        )
        self.last_deliberation_stats = delib_stats
        self.deliberation_stats_by_prop[int(proposition_id)] = delib_stats
        self.deliberations_by_prop[int(proposition_id)] = deliberation_record

        print(
            f"[Baseline] Proposição {proposition_id}: {reports_processed}/{len(prop_reports_models)} "
            f"relatório(s) processado(s), {len(loaded_amendments)} emenda(s) aprovada(s) carregada(s) "
            f"(catálogo: {len(catalog.by_id)} emendas)."
        )
        return loaded_amendments

    def apply_amendments(
        self,
        initial_xml: str,
        approved_amendments: list[Emenda],
        tipo_norma: Optional[str] = None,
    ) -> str:
        """
        Fase 2: Aplica sequencialmente uma lista pré-computada de emendas
        aprovadas sobre um XML base.
        """
        current_xml = initial_xml
        changes_extracted = 0
        changes_applied = 0
        changes_failed = 0
        change_failures: list[dict[str, Any]] = []

        for amendment in approved_amendments:
            changes = self.get_changes(amendment, current_xml)
            changes_extracted += len(changes)
            for change in changes:
                current_xml = self.apply_amendment_change(change, current_xml, tipo_norma=tipo_norma)
                if self._last_change_applied:
                    changes_applied += 1
                else:
                    changes_failed += 1
                    change_failures.append(
                        {
                            "id_emenda": int(amendment.id),
                            "numero_emenda": int(amendment.numero),
                            "tipo": change.tipo.value if hasattr(change.tipo, "value") else str(change.tipo),
                            "id_lexml": change.id_lexml,
                            "motivo": self._last_change_error or "erro_desconhecido",
                        }
                    )

        prop_id = approved_amendments[0].id_proposicao if approved_amendments else None
        delib_stats = (
            self.deliberation_stats_by_prop.get(int(prop_id), {})
            if prop_id is not None
            else self.last_deliberation_stats
        )
        self.last_execution_stats = {
            "reports_processed": delib_stats.get("reports_processed", 0),
            "changes_extracted": changes_extracted,
            "changes_applied": changes_applied,
            "changes_failed": changes_failed,
            "change_failures": change_failures,
        }
        return current_xml

    # ------------------------------------------------------------------
    # Operações de deliberação e extração via LLM
    # ------------------------------------------------------------------

    def get_amendments_deliberations(self, report: Relatorio) -> list[DeliberacaoEmenda]:
        """Extrai a lista bruta de deliberações de emendas a partir do texto do relatório."""
        user_prompt = f"""Extraia a deliberação final de todas as emendas contidas no relatório legislativo abaixo:

        <relatorio>
        {report.texto}
        </relatorio>"""
        response = self.llm_client.call(
            SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO,
            user_prompt,
            response_format=DeliberacoesEmenda,
            metadata={
                "etapa": "deliberacao_relatorio",
                "id_relatorio": int(report.id),
                "id_emenda": -1,
            },
        )
        return list(response.deliberacoes)

    def get_amendments_status(self, report: Relatorio) -> dict[int, DeliberacaoEmenda]:
        """Extrai a deliberação final das emendas mapeada por número (compatibilidade)."""
        return {item.num_emenda: item for item in self.get_amendments_deliberations(report)}

    def update_amendments_status(
        self,
        amendments: dict[int, Emenda],
        extracted_status: dict[int, DeliberacaoEmenda],
    ) -> None:
        """Atualiza in-place o objeto `deliberacao` de cada emenda mapeada."""
        for amendment_id, deliberation in extracted_status.items():
            if amendment_id in amendments:
                amendments[amendment_id].deliberacao = deliberation

    def get_approved_amendments(self, amendments: dict[int, Emenda]) -> list[Emenda]:
        """Filtra apenas as emendas aprovadas integral ou parcialmente."""
        return [
            amendment
            for amendment in amendments.values()
            if amendment.deliberacao
            and amendment.deliberacao.status
            in (StatusEmenda.APROVADA, StatusEmenda.APROVADA_PARCIALMENTE)
        ]

    def get_changes(self, amendment: Emenda, current_xml: str) -> list[AlteracaoDispositivo]:
        """Solicita ao LLM as operações estruturadas (supressiva, modificativa, aditiva)."""
        if isinstance(self.llm_client, FakeLLMClient):
            user_prompt = f"{amendment.id}"
        else:
            deliberation_note = (
                amendment.deliberacao.justificativa
                if (
                    amendment.deliberacao
                    and amendment.deliberacao.status == StatusEmenda.APROVADA_PARCIALMENTE
                )
                else "Aprovada integralmente"
            )
            user_prompt = f"""Aplique a emenda abaixo sobre o XML do texto inicial, retornando as mudanças estruturadas.
            <xml_texto_inicial>
            {current_xml}
            </xml_texto_inicial>

            <texto_emenda>
            {amendment.texto}
            </texto_emenda>

            <deliberacao>
            {deliberation_note}
            </deliberacao>
            """

        response = self.llm_client.call(
            SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA,
            user_prompt,
            response_format=AlteracoesDispositivo,
            metadata={
                "etapa": "extracao_alteracoes_emenda",
                "id_relatorio": -1,
                "id_emenda": int(amendment.id),
            },
        )
        return response.mudancas

    # ------------------------------------------------------------------
    # Manipulação estrutural da árvore LexML XML
    # ------------------------------------------------------------------

    def apply_amendment_change(self, change: AlteracaoDispositivo, xml_string: str, tipo_norma: Optional[str] = None) -> str:
        """
        Aplica uma mudança estruturada no XML LexML usando o mesmo `LexMLTreeEditor`
        da arquitetura multiagente em modo permissivo (`strict_hierarchy=False`) e
        tentativa única (sem agente corretor), garantindo paridade de engenharia.
        """
        self._last_change_applied = False
        self._last_change_error = None

        res = self.tree_editor.apply_change(
            change,
            xml_string,
            strict_hierarchy=False,
        )
        if res.success:
            self._last_change_applied = True
            print(
                f"Sucesso [Baseline]: Dispositivo ({change.id_lexml}) "
                f"atualizado ({change.tipo.value})."
            )
            return res.xml

        self._last_change_error = f"{res.error_code}:{res.error_message}"
        print(
            f"Aviso [Baseline XML]: Falha ({res.error_code}) em '{change.id_lexml}': "
            f"{res.error_message}"
        )
        return xml_string