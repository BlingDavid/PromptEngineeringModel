"""SQLite-backed persistent Project Memory store."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from .models import ProjectMemoryPatch, ProjectState, utc_now


def default_db_path() -> Path:
    env_path = os.getenv("PROMPT_ARCHITECT_DB")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return Path.home() / ".prompt_architect" / "projects.db"


class ProjectStore:
    """Persists ProjectState snapshots and full turn histories in SQLite."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path).expanduser().resolve() if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    state_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_projects_updated
                ON projects(updated_at DESC)
                """
            )

    def save(self, project: ProjectState) -> ProjectState:
        project.updated_at = utc_now()
        payload = project.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (project_id, name, updated_at, state_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    name = excluded.name,
                    updated_at = excluded.updated_at,
                    state_json = excluded.state_json
                """,
                (project.project_id, project.name, project.updated_at.isoformat(), payload),
            )
        return project

    def get(self, project_id: str) -> ProjectState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        if not row:
            return None
        return ProjectState.model_validate_json(row["state_json"])

    def list_projects(self) -> list[ProjectState]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT state_json FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        return [ProjectState.model_validate_json(r["state_json"]) for r in rows]

    def patch_memory(self, project_id: str, patch: ProjectMemoryPatch) -> ProjectState | None:
        project = self.get(project_id)
        if not project:
            return None
        updates = patch.model_dump(exclude_none=True)
        for field, value in updates.items():
            setattr(project, field, value)
        return self.save(project)

    def delete(self, project_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM projects WHERE project_id = ?",
                (project_id,),
            )
        return cursor.rowcount > 0
