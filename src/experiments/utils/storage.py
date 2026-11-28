import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel


class SQLiteStorage:
    def __init__(
        self,
        db_path: str | Path = "../data/storage/llm_traces.db",
        run_id: str = "baseline_v1",
    ) -> None:
        self.db_path = Path(db_path)
        self.run_id = run_id
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    urn_norma TEXT NOT NULL,
                    id_proposicao INTEGER NOT NULL,
                    mode TEXT NOT NULL,
                    etapa TEXT NOT NULL,
                    id_relatorio INTEGER NOT NULL DEFAULT -1,
                    id_emenda INTEGER NOT NULL DEFAULT -1,
                    model TEXT NOT NULL,
                    system_prompt TEXT NOT NULL,
                    user_prompt TEXT NOT NULL,
                    raw_response TEXT NOT NULL,
                    parsed_ok INTEGER NOT NULL DEFAULT 1,
                    error_msg TEXT,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    latency_ms REAL,
                    extra_metadata TEXT,
                    UNIQUE(run_id, urn_norma, id_proposicao, mode, etapa, id_relatorio, id_emenda)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_traces_run_urn ON llm_traces(run_id, urn_norma);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_traces_etapa ON llm_traces(run_id, etapa, parsed_ok);"
            )

    def get(
        self,
        *,
        urn_norma: str,
        id_proposicao: int,
        mode: str,
        etapa: str,
        id_relatorio: int = -1,
        id_emenda: int = -1,
        **_: Any,  # ignora chaves extras que possam vir de base_metadata
    ) -> Optional[str]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                SELECT raw_response
                FROM llm_traces
                WHERE run_id = ?
                  AND urn_norma = ?
                  AND id_proposicao = ?
                  AND mode = ?
                  AND etapa = ?
                  AND id_relatorio = ?
                  AND id_emenda = ?
                  AND parsed_ok = 1
                LIMIT 1
                """,
                (
                    self.run_id,
                    str(urn_norma),
                    int(id_proposicao),
                    str(mode),
                    str(etapa),
                    int(id_relatorio) if id_relatorio is not None else -1,
                    int(id_emenda) if id_emenda is not None else -1,
                ),
            )
            row = cursor.fetchone()
            return row[0] if row else None

    def save(
        self,
        *,
        urn_norma: str,
        id_proposicao: int,
        mode: str,
        etapa: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        raw_response: BaseModel | str,
        id_relatorio: int = -1,
        id_emenda: int = -1,
        parsed_ok: bool = True,
        error_msg: Optional[str] = None,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        latency_ms: Optional[float] = None,
        **extra_metadata: Any,
    ) -> None:
        serialized = (
            raw_response.model_dump_json()
            if isinstance(raw_response, BaseModel)
            else str(raw_response)
        )
        extra_json = (
            json.dumps(extra_metadata, default=str, ensure_ascii=False)
            if extra_metadata
            else None
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_traces (
                    run_id, timestamp, urn_norma, id_proposicao, mode, etapa,
                    id_relatorio, id_emenda, model, system_prompt, user_prompt,
                    raw_response, parsed_ok, error_msg, prompt_tokens,
                    completion_tokens, latency_ms, extra_metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.run_id,
                    datetime.now(timezone.utc).isoformat(),
                    str(urn_norma),
                    int(id_proposicao),
                    str(mode),
                    str(etapa),
                    int(id_relatorio) if id_relatorio is not None else -1,
                    int(id_emenda) if id_emenda is not None else -1,
                    model,
                    system_prompt,
                    user_prompt,
                    serialized,
                    int(parsed_ok),
                    error_msg,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    extra_json,
                ),
            )