from __future__ import annotations

import re
from difflib import SequenceMatcher

from pydantic import ValidationError

from .config import Settings
from .llm_client import LLMClient
from .utils import CandidateQA, Chunk, VerificationResult, load_prompt


class QAVerifier:
    def __init__(self, settings: Settings, llm_client: LLMClient, min_confidence: float = 0.75) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.min_confidence = min_confidence
        self.prompt_template = load_prompt(settings.prompts_dir / "verification_prompt.txt")

    def verify(self, candidate: CandidateQA, chunk: Chunk) -> tuple[VerificationResult | None, str | None]:
        source_passage = self._resolve_source_passage(candidate, chunk.text)
        if not source_passage:
            return None, None

        user_prompt = self.prompt_template.format(
            question=candidate.question,
            answer=candidate.ground_truth_answer,
            source_passage=source_passage,
        )
        try:
            data = self.llm_client.chat_json(
                system_prompt="You are a strict financial QA verifier.",
                user_prompt=user_prompt,
                temperature=self.settings.verification_temperature,
            )
            result = VerificationResult.model_validate(data)
        except ValidationError:
            return None, None

        if result.supported and result.confidence >= self.min_confidence:
            return result, source_passage
        return None, None

    def _resolve_source_passage(self, candidate: CandidateQA, chunk_text: str) -> str | None:
        passage = candidate.source_passage.strip()
        if passage and passage in chunk_text:
            return passage

        normalized_chunk = self._normalize(chunk_text)
        normalized_passage = self._normalize(passage)
        if normalized_passage and normalized_passage in normalized_chunk:
            return self._best_window_for_text(passage, chunk_text)

        keyword_excerpt = self._excerpt_around_keywords(
            chunk_text,
            f"{candidate.question} {candidate.ground_truth_answer}",
        )
        if keyword_excerpt:
            similarity = SequenceMatcher(
                None,
                self._normalize(passage)[:1000],
                self._normalize(keyword_excerpt)[:1000],
            ).ratio()
            if similarity >= 0.35 or self._answer_terms_present(candidate.ground_truth_answer, keyword_excerpt):
                return keyword_excerpt
        return None

    def _best_window_for_text(self, passage: str, chunk_text: str, window_chars: int = 1800) -> str:
        words = [word for word in re.findall(r"[A-Za-z0-9$%.]+", passage) if len(word) > 3]
        for word in words[:10]:
            index = chunk_text.lower().find(word.lower())
            if index != -1:
                start = max(0, index - window_chars // 3)
                end = min(len(chunk_text), start + window_chars)
                return chunk_text[start:end].strip()
        return chunk_text[:window_chars].strip()

    def _excerpt_around_keywords(self, chunk_text: str, hint: str, window_chars: int = 1800) -> str | None:
        terms = [
            term.lower()
            for term in re.findall(r"[A-Za-z0-9$%.]+", hint)
            if len(term) > 3 and term.lower() not in {"what", "which", "from", "that", "with", "does"}
        ]
        best_index = -1
        best_score = 0
        lower_chunk = chunk_text.lower()
        for match in re.finditer(r"\n|\. ", chunk_text):
            start = match.end()
            window = lower_chunk[start : start + window_chars]
            score = sum(1 for term in set(terms) if term in window)
            if score > best_score:
                best_score = score
                best_index = start

        if best_index == -1 or best_score < 2:
            return None
        return chunk_text[best_index : best_index + window_chars].strip()

    def _answer_terms_present(self, answer: str, source: str) -> bool:
        answer_terms = [term.lower() for term in re.findall(r"[A-Za-z0-9$%.]+", answer) if len(term) > 2]
        source_lower = source.lower()
        if not answer_terms:
            return False
        present = sum(1 for term in set(answer_terms) if term in source_lower)
        return present / max(1, len(set(answer_terms))) >= 0.5

    def _normalize(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()
