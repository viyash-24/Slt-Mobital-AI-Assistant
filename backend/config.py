from functools import lru_cache
import json
import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    google_api_key: str = ""
    google_genai_use_vertexai: bool = False
    google_application_credentials: str = ""
    google_cloud_project: str = ""
    google_cloud_location: str = "global"
    google_cloud_live_location: str = "us-central1"
    database_url: str = ""
    cors_origins: str = "http://localhost:3000"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_live_model: str = "gemini-3.8-live"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    pgvector_collection: str = "slt_mobitel_knowledge"
    gemini_temperature: float = 0.2
    gemini_top_p: float = 0.95
    gemini_max_output_tokens: int = 1024
    gemini_thinking_level: str = "medium"
    gemini_request_timeout: float = 30.0

    model_config = SettingsConfigDict(
        env_file=_BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def database_configured(self) -> bool:
        return bool(self.database_url.strip())

    @property
    def vertex_credentials_path(self) -> Path | None:
        raw = (
            self.google_application_credentials.strip()
            or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        )
        if not raw:
            return None
        candidate = Path(raw)
        if not candidate.is_absolute() and not candidate.exists():
            backend_rel = _BACKEND_DIR / candidate
            if backend_rel.exists():
                return backend_rel
        return candidate

    @property
    def use_vertex_ai(self) -> bool:
        if self.google_genai_use_vertexai:
            return True
        if self.vertex_credentials_path is not None and not self.google_api_key.strip():
            return True
        return False

    @property
    def resolved_gcp_project(self) -> str:
        explicit = self.google_cloud_project.strip() or os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
        if explicit:
            return explicit
        cred_path = self.vertex_credentials_path
        if cred_path is not None and cred_path.is_file():
            try:
                data = json.loads(cred_path.read_text(encoding="utf-8"))
                project_id = str(data.get("project_id", "")).strip()
                if project_id:
                    return project_id
            except Exception:
                return ""
        return ""

    @property
    def vertex_ready(self) -> bool:
        cred_path = self.vertex_credentials_path
        if self.google_application_credentials.strip() and (cred_path is None or not cred_path.is_file()):
            return False
        if cred_path is not None and not cred_path.is_file():
            return False
        return bool(self.resolved_gcp_project)

    @property
    def ai_configured(self) -> bool:
        if self.use_vertex_ai:
            return self.vertex_ready
        return bool(self.google_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
