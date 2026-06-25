"""Centralised configuration via pydantic-settings.

All values can be overridden through environment variables. A `.env` file in the
repo root is loaded automatically.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the RAG pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_",
        extra="ignore",
    )

    # -- LLM ----------------------------------------------------------------
    llm_provider: Literal["openai", "fake"] = Field(
        default="fake",
        description="`openai` uses ChatOpenAI; `fake` uses an offline deterministic stub.",
    )
    openai_model: str = Field(default="gpt-4o-mini")
    openai_api_key: str | None = Field(default=None)
    temperature: float = Field(default=0.0)

    # -- Retrieval ----------------------------------------------------------
    top_k: int = Field(default=4, ge=1, le=20)
    embedding_dim: int = Field(default=384, description="Used by FakeEmbeddings.")
    embedding_provider: Literal["openai", "fake"] = Field(default="fake")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    # -- Graph control ------------------------------------------------------
    max_rewrites: int = Field(default=2, ge=0, le=5)
    max_regenerations: int = Field(default=1, ge=0, le=5)
    relevance_threshold: int = Field(
        default=1,
        description="Minimum number of relevant docs required to proceed to generation.",
    )

    # -- Tracking -----------------------------------------------------------
    usage_log_path: str | None = Field(
        default=None,
        description="If set, every CallRecord is appended as JSONL to this path.",
    )
