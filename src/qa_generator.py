from __future__ import annotations

from pydantic import ValidationError

from .config import Settings
from .llm_client import LLMClient
from .utils import CandidateQA, Chunk, load_prompt


class QAGenerator:
    def __init__(self, settings: Settings, llm_client: LLMClient) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.prompt_template = load_prompt(settings.prompts_dir / "qa_generation_prompt.txt")

    def generate(self, chunk: Chunk, question_count: int = 5) -> list[CandidateQA]:
        user_prompt = self.prompt_template.format(
            section=chunk.section,
            source_passage=chunk.text,
            question_count=question_count,
        )
        data = self.llm_client.chat_json(
            system_prompt="You are a careful financial document QA dataset generator.",
            user_prompt=user_prompt,
            temperature=self.settings.generation_temperature,
        )
        rows = data.get("qa_pairs", data) if isinstance(data, dict) else data
        if not isinstance(rows, list):
            return []

        candidates: list[CandidateQA] = []
        for row in rows:
            try:
                candidates.append(CandidateQA.model_validate(row))
            except ValidationError:
                continue
        return candidates
