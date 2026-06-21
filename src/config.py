from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .utils import ensure_dir


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    output_dir: Path
    prompts_dir: Path
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_timeout_seconds: int
    generation_temperature: float
    verification_temperature: float
    sec_user_agent: str


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    data_dir = PROJECT_ROOT / "data"
    raw_dir = ensure_dir(data_dir / "raw")
    processed_dir = ensure_dir(data_dir / "processed")
    output_dir = ensure_dir(data_dir / "output")
    prompts_dir = PROJECT_ROOT / "prompts"

    return Settings(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        output_dir=output_dir,
        prompts_dir=prompts_dir,
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        llm_timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "90")),
        generation_temperature=float(os.getenv("LLM_GENERATION_TEMPERATURE", "0.2")),
        verification_temperature=float(os.getenv("LLM_VERIFICATION_TEMPERATURE", "0.0")),
        sec_user_agent=os.getenv(
            "SEC_USER_AGENT",
            "CaliperLabsAssignment/1.0 contact@example.com",
        ).strip(),
    )
