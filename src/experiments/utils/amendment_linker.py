import re
from datetime import date, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd

from models import DeliberacaoEmenda, Emenda, Relatorio, StatusEmenda


class AmendmentGroup:
    REGULAR = "REGULAR"
    ESPECIAL = "ESPECIAL"
    SUBSTITUTIVO = "SUBSTITUTIVO"


_SUBSTITUTIVO_KEYWORDS = (
    "substitutivo",
    "subemenda substitutiva",
)

_ESPECIAL_KEYWORDS = (
    "emenda de redação",
    "emenda de redacao",
    "emenda aglutinativa",
    "emenda de relator",
    "subemenda de relator",
)


def classify_amendment_group(tipo: Optional[str]) -> str:
    """Classifica o tipo da emenda em REGULAR, ESPECIAL ou SUBSTITUTIVO."""
    tipo_norm = (tipo or "").strip().lower()
    if any(k in tipo_norm for k in _SUBSTITUTIVO_KEYWORDS):
        return AmendmentGroup.SUBSTITUTIVO
    if any(k in tipo_norm for k in _ESPECIAL_KEYWORDS):
        return AmendmentGroup.ESPECIAL
    return AmendmentGroup.REGULAR


def _tokenize(text: Optional[str]) -> set[str]:
    if not text:
        return set()
    return {t for t in re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", text.lower())}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


class AmendmentCatalog:
    """
    Catálogo completo de emendas de uma proposição indexado por `id_emenda` (único),
    com linking determinístico em cascata entre deliberações extraídas de relatórios
    (`num_emenda`) e os documentos individuais das emendas (`emenda_<id>.txt`).
    """

    def __init__(self, prop_amendments_df: pd.DataFrame) -> None:
        clean_df = prop_amendments_df.replace({np.nan: None})
        self.by_id: dict[int, Emenda] = {}
        self.group_by_id: dict[int, str] = {}
        self.by_numero: dict[int, list[int]] = {}
        self.match_meta_by_id: dict[int, dict[str, Any]] = {}
        self.raw_deliberations_by_report: list[dict[str, Any]] = []

        for item in clean_df.to_dict(orient="records"):
            emenda = Emenda(**item)
            eid = int(emenda.id)
            group = classify_amendment_group(emenda.tipo)
            self.by_id[eid] = emenda
            self.group_by_id[eid] = group
            self.by_numero.setdefault(int(emenda.numero), []).append(eid)
            self.match_meta_by_id[eid] = {
                "group": group,
                "source_report_id": None,
                "match_rule": (
                    "excluded_substitutivo"
                    if group == AmendmentGroup.SUBSTITUTIVO
                    else "unmatched"
                ),
            }

    @property
    def expected_regular_numbers(self) -> list[int]:
        """Números de emendas elegíveis (não-substitutivas) esperados na proposição."""
        return sorted(
            {
                int(e.numero)
                for eid, e in self.by_id.items()
                if self.group_by_id[eid] != AmendmentGroup.SUBSTITUTIVO
            }
        )

    @property
    def duplicate_numbers_count(self) -> int:
        return sum(1 for ids in self.by_numero.values() if len(ids) > 1)

    def _resolve_target(
        self,
        deliberation: DeliberacaoEmenda,
        report_date: Optional[date],
    ) -> tuple[Optional[int], str]:
        """Resolve o `id_emenda` alvo em cascata (temporal -> grupo -> desempate)."""
        candidate_ids = [
            eid
            for eid in self.by_numero.get(int(deliberation.num_emenda), [])
            if self.group_by_id[eid] != AmendmentGroup.SUBSTITUTIVO
        ]
        if not candidate_ids:
            has_subst = bool(self.by_numero.get(int(deliberation.num_emenda)))
            return None, "only_substitutivo_for_number" if has_subst else "number_not_in_dataset"

        # 1. Filtro temporal (margem de 1 dia por fuso/horário)
        temporal_suffix = ""
        if report_date is not None:
            cutoff = report_date + timedelta(days=1)
            temporal_ok = [
                eid
                for eid in candidate_ids
                if self.by_id[eid].data_apresentacao is None
                or self.by_id[eid].data_apresentacao.date() <= cutoff
            ]
            if temporal_ok:
                candidate_ids = temporal_ok
            else:
                temporal_suffix = "_temporal_fallback"

        # 2. Prioridade por grupo: REGULAR -> ESPECIAL
        regular_ids = [
            eid for eid in candidate_ids if self.group_by_id[eid] == AmendmentGroup.REGULAR
        ]
        if regular_ids:
            pool = regular_ids
            base_rule = "matched_regular"
        else:
            pool = candidate_ids
            base_rule = "matched_especial_fallback"

        if len(pool) == 1:
            return pool[0], f"{base_rule}{temporal_suffix}"

        # 3. Desempate se ainda houver >1 candidata no mesmo grupo
        just_tokens = _tokenize(deliberation.justificativa)

        def _tie_break_key(eid: int) -> tuple[float, str, int]:
            em = self.by_id[eid]
            meta_tokens = _tokenize(f"{em.ementa or ''} {em.descricao or ''}")
            sim = _jaccard(just_tokens, meta_tokens)
            dt_str = em.data_apresentacao.isoformat() if em.data_apresentacao else ""
            # Maior similaridade primeiro, depois data mais antiga, depois menor id
            return (-sim, dt_str, eid)

        selected_id = sorted(pool, key=_tie_break_key)[0]
        return selected_id, f"{base_rule}_tiebreak{temporal_suffix}"

    def apply_report_deliberations(
        self,
        report: Relatorio,
        deliberacoes: list[DeliberacaoEmenda],
    ) -> None:
        """Registra as deliberações brutas de um relatório e vincula aos `id_emenda`."""
        report_entries: list[dict[str, Any]] = []
        for delib in deliberacoes:
            target_id, match_rule = self._resolve_target(delib, report.data_apresentacao)
            if target_id is not None:
                self.by_id[target_id].deliberacao = delib
                self.match_meta_by_id[target_id] = {
                    "group": self.group_by_id[target_id],
                    "source_report_id": int(report.id),
                    "match_rule": match_rule,
                }
            report_entries.append(
                {
                    "num_emenda": int(delib.num_emenda),
                    "status": delib.status.value if delib.status else None,
                    "justificativa": delib.justificativa,
                    "matched_id_emenda": target_id,
                    "match_rule": match_rule,
                }
            )

        self.raw_deliberations_by_report.append(
            {
                "id_relatorio": int(report.id),
                "data_apresentacao": str(report.data_apresentacao),
                "deliberacoes_count": len(report_entries),
                "deliberacoes": report_entries,
            }
        )

    def get_approved_amendments(self) -> list[Emenda]:
        """Retorna emendas aprovadas (integral ou parcialmente), ordenadas por (numero, id)."""
        approved = [
            emenda
            for eid, emenda in self.by_id.items()
            if self.group_by_id[eid] != AmendmentGroup.SUBSTITUTIVO
            and emenda.deliberacao is not None
            and emenda.deliberacao.status
            in (StatusEmenda.APROVADA, StatusEmenda.APROVADA_PARCIALMENTE)
        ]
        return sorted(approved, key=lambda a: (int(a.numero), int(a.id)))

    def build_summary(
        self,
        *,
        proposition_id: int,
        reports_total: int,
        reports_processed: int,
        reports_missing_txt: int,
        approved_amendments: list[Emenda],
        loaded_amendments: list[Emenda],
        missing_amendments_txt: list[int],
        extra_stats: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Retorna `(delib_stats, deliberation_record)`:
          - `delib_stats`: métricas compactas para `baseline_metrics.parquet`
          - `deliberation_record`: auditoria completa (`raw_deliberations_by_report` + `amendments_catalog`)
        """
        status_counts: dict[str, int] = {}
        group_counts: dict[str, int] = {}
        catalog_rows: list[dict[str, Any]] = []

        for eid in sorted(self.by_id.keys(), key=lambda i: (int(self.by_id[i].numero), i)):
            em = self.by_id[eid]
            meta = self.match_meta_by_id[eid]
            group = meta["group"]
            group_counts[group] = group_counts.get(group, 0) + 1

            status_label = (
                em.deliberacao.status.value
                if em.deliberacao and em.deliberacao.status
                else (
                    "Excluída (Substitutivo)"
                    if group == AmendmentGroup.SUBSTITUTIVO
                    else "Sem deliberação"
                )
            )
            status_counts[status_label] = status_counts.get(status_label, 0) + 1

            catalog_rows.append(
                {
                    "id_emenda": eid,
                    "numero": int(em.numero),
                    "tipo": em.tipo,
                    "orgao": em.orgao,
                    "data_apresentacao": (
                        em.data_apresentacao.isoformat() if em.data_apresentacao else None
                    ),
                    "group": group,
                    "status": status_label,
                    "justificativa": em.deliberacao.justificativa if em.deliberacao else None,
                    "source_report_id": meta["source_report_id"],
                    "match_rule": meta["match_rule"],
                }
            )

        unmatched_deliberations = [
            {
                "id_relatorio": rep["id_relatorio"],
                "num_emenda": item["num_emenda"],
                "status": item["status"],
                "match_rule": item["match_rule"],
            }
            for rep in self.raw_deliberations_by_report
            for item in rep["deliberacoes"]
            if item["matched_id_emenda"] is None
        ]

        delib_stats: dict[str, Any] = {
            "id_proposicao": int(proposition_id),
            "total_amendments_in_dataset": int(len(self.by_id)),
            "unique_amendment_numbers": int(len(self.by_numero)),
            "duplicate_amendment_numbers_count": int(self.duplicate_numbers_count),
            "group_counts": group_counts,
            "reports_total": int(reports_total),
            "reports_processed": int(reports_processed),
            "reports_missing_txt": int(reports_missing_txt),
            "status_counts": status_counts,
            "unmatched_deliberations_count": int(len(unmatched_deliberations)),
            "approved_amendments_total": int(len(approved_amendments)),
            "approved_amendments_loaded": int(len(loaded_amendments)),
            "approved_amendment_ids": [int(a.id) for a in loaded_amendments],
            "approved_amendment_numbers": [int(a.numero) for a in loaded_amendments],
            "missing_amendments_txt": missing_amendments_txt,
        }
        if extra_stats:
            delib_stats.update(extra_stats)

        deliberation_record = {
            "stats": delib_stats,
            "unmatched_deliberations": unmatched_deliberations,
            "raw_deliberations_by_report": self.raw_deliberations_by_report,
            "amendments_catalog": catalog_rows,
        }
        return delib_stats, deliberation_record
