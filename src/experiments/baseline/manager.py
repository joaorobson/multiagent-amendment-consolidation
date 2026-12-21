from pathlib import Path
from typing import Any, Optional
import numpy as np
import pandas as pd
from lxml import etree

from experiments.llm import FakeLLMClient
from experiments.llm.prompts import (
    SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA,
    SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO,
    SYSTEM_PROMPT_EXTRACAO_ALTERACOES_VETO
)
from models import (
    DeliberacaoEmenda,
    DeliberacoesEmenda,
    Emenda,
    AlteracaoDispositivo,
    AlteracoesDispositivo,
    StatusEmenda,
    TipoAlteracao,
    Relatorio
)


class BaselineManager:
    def __init__(self, llm_client, lexml_parser):
        self.llm_client = llm_client
        self.lexml_parser = lexml_parser
        self.xml_parser = etree.XMLParser(remove_blank_text=True, encoding="utf-8")
        self.ns = {"lex": "http://www.lexml.gov.br/1.0"}
        self.last_deliberation_stats: dict[str, Any] = {}
        self.last_execution_stats: dict[str, Any] = {}
        self._last_change_applied: bool = False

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
        prop_amendments_df = amendments_df[
            amendments_df.id_proposicao == proposition_id
        ].replace({np.nan: None})
        amendments_map = {
            item["numero"]: Emenda(**item)
            for item in prop_amendments_df.to_dict(orient="records")
        }
        print("map", amendments_map)

        prop_reports = reports_df[
            reports_df.id_proposicao == proposition_id
        ].sort_values(by="data_apresentacao").copy()

        if not prop_reports.empty:
            prop_reports["data_apresentacao"] = pd.to_datetime(
                prop_reports["data_apresentacao"]
            ).dt.date

        prop_reports_models = [Relatorio(**item) for item in prop_reports.to_dict(orient="records")]
        reports_processed = 0
        for report in prop_reports_models:
            report_path = txts_dir / "relatorios" / "txts" / f"relatorio_{report.id}.txt"
            if not report_path.exists():
                print(f"Aviso [Baseline]: Relatório não encontrado: {report_path}")
                continue
            report.texto = report_path.read_text(encoding="utf-8")
            extracted_status = self.get_amendments_status(report)
            print('status', extracted_status)
            self.update_amendments_status(amendments_map, extracted_status)
            reports_processed += 1

        self.last_deliberation_stats = {
            "reports_processed": reports_processed,
        }

        approved_amendments = sorted(
            self.get_approved_amendments(amendments_map),
            key=lambda a: a.numero,
        )
        print('approved', approved_amendments)
        loaded_amendments: list[Emenda] = []
        for amendment in approved_amendments:
            amendment_path = txts_dir / "emendas" / "txts" / f"emenda_{amendment.id}.txt"
            if not amendment_path.exists():
                print(f"Aviso [Baseline]: Texto da emenda não encontrado: {amendment_path}")
                continue
            amendment.texto = amendment_path.read_text(encoding="utf-8")
            loaded_amendments.append(amendment)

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

        for amendment in approved_amendments:
            changes = self.get_changes(amendment, current_xml)
            changes_extracted += len(changes)
            for change in changes:
                current_xml = self.apply_amendment_change(change, current_xml)
                if self._last_change_applied:
                    changes_applied += 1
                else:
                    changes_failed += 1

        self.last_execution_stats = {
            **self.last_deliberation_stats,
            "changes_extracted": changes_extracted,
            "changes_applied": changes_applied,
            "changes_failed": changes_failed,
        }
        return current_xml

    # ------------------------------------------------------------------
    # Operações de deliberação e extração via LLM
    # ------------------------------------------------------------------

    def get_amendments_status(self, report: Relatorio) -> dict[int, DeliberacaoEmenda]:
        """Extrai a deliberação final das emendas a partir do texto do relatório."""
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
        return {item.num_emenda: item for item in response.deliberacoes}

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
        Aplica uma mudança estruturada no XML LexML, convertendo `change.paragrafos_xhtml`
        em nós LexML via `lexml_parser.parse_articulacao`.
        """
        self._last_change_applied = False
        if not change.id_lexml:
            print("Aviso [Baseline XML]: Emenda sem id_lexml definido.")
            return xml_string

        try:
            tree = etree.fromstring(xml_string.encode("utf-8"), parser=self.xml_parser)

            target_elements = tree.xpath("//*[@id=$target_id]", target_id=change.id_lexml)
            if not target_elements:
                print(f"Aviso [Baseline XML]: Elemento com id '{change.id_lexml}' não encontrado.")
                return xml_string

            target = target_elements[0]
            parent = target.getparent()
            if parent is None:
                print(f"Aviso [Baseline XML]: Elemento '{change.id_lexml}' não possui nó pai.")
                return xml_string

            target_tag = etree.QName(target).localname

            if change.tipo == TipoAlteracao.SUPRESSIVA:
                parent.remove(target)
                print(f"Sucesso [Baseline]: Dispositivo {target_tag} ({change.id_lexml}) suprimido.")
            else:
                if not change.paragrafos_xhtml:
                    print(f"Aviso [Baseline XML]: paragrafos_xhtml vazio para {change.id_lexml}.")
                    return xml_string

                change_xml = self.lexml_parser.parse_articulacao(change.paragrafos_xhtml)
                if not change_xml or not change_xml.strip():
                    print(f"Aviso [Baseline XML]: parse_articulacao retornou vazio para {change.id_lexml}.")
                    return xml_string

                fragment_root = etree.fromstring(change_xml.encode("utf-8"), parser=self.xml_parser)
                new_nodes = list(fragment_root)

                if not new_nodes:
                    print(f"Aviso [Baseline XML]: Nenhum nó encontrado no fragmento XML para {change.id_lexml}.")
                    return xml_string

                parent_id = parent.get("id")
                if parent_id:
                    for node in new_nodes:
                        self._prefix_fragment_ids(node, parent_id)

                if change.tipo == TipoAlteracao.MODIFICATIVA:
                    target_idx = parent.index(target)
                    parent.remove(target)
                    for offset, new_node in enumerate(new_nodes):
                        parent.insert(target_idx + offset, new_node)

                elif change.tipo == TipoAlteracao.ADITIVA:
                    anchor = target
                    for new_node in new_nodes:
                        anchor.addnext(new_node)
                        anchor = new_node

                print(
                    f"Sucesso [Baseline]: Dispositivo {target_tag} ({change.id_lexml}) "
                    f"atualizado ({change.tipo.value})."
                )

            self._last_change_applied = True
            return etree.tostring(
                tree,
                encoding="utf-8",
                xml_declaration=True,
                pretty_print=True,
            ).decode("utf-8")

        except Exception as e:
            print(f"Erro crítico [Baseline XML] ao processar o XML: {e}")
            return xml_string

    def _prefix_fragment_ids(self, fragment: etree._Element, parent_id: str) -> None:
        """
        Ajusta os IDs gerados isoladamente pelo parseArticulacao (ex.: 'inc6', 'par1u')
        para herdarem o prefixo do dispositivo pai no XML original (ex.: 'art6_cpt_inc6').
        """
        for element in fragment.iter():
            current_id = element.get("id")
            if current_id and not current_id.startswith(parent_id):
                element.set("id", f"{parent_id}_{current_id}")