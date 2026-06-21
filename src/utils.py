from __future__ import annotations

import json
import re
import string
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


QuestionType = Literal[
    "fact_extraction",
    "numeric_calculation",
    "comparison",
    "multi_step_reasoning",
]
Difficulty = Literal["easy", "medium", "hard"]


class Chunk(BaseModel):
    chunk_id: str
    section: str
    text: str
    start_char: int
    end_char: int

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("chunk text cannot be empty")
        return value.strip()


class CandidateQA(BaseModel):
    question: str
    ground_truth_answer: str = Field(alias="answer")
    source_passage: str
    question_type: QuestionType
    difficulty: Difficulty

    model_config = {"populate_by_name": True}

    @field_validator("question", "ground_truth_answer", "source_passage")
    @classmethod
    def required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field cannot be empty")
        return value


class VerificationResult(BaseModel):
    supported: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class FinalQARow(BaseModel):
    id: str
    company: str
    ticker: str
    filing_year: str
    filing_url: str
    section: str
    question: str
    ground_truth_answer: str
    source_passage: str
    question_type: QuestionType
    difficulty: Difficulty
    verification: VerificationResult


class FilingMetadata(BaseModel):
    company: str
    ticker: str
    filing_year: str
    filing_url: str
    accession_number: str | None = None
    local_path: Path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def strip_markdown_json_fence(text: str) -> str:
    text = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def parse_json_like(content: str) -> Any:
    """Parse model JSON, tolerating markdown fences and leading/trailing prose."""
    cleaned = strip_markdown_json_fence(content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start_positions = [pos for pos in (cleaned.find("["), cleaned.find("{")) if pos != -1]
    if not start_positions:
        raise ValueError("No JSON object or array found in model response")
    start = min(start_positions)
    end = max(cleaned.rfind("]"), cleaned.rfind("}"))
    if end <= start:
        raise ValueError("Could not locate a complete JSON object or array in model response")
    return json.loads(cleaned[start : end + 1])


def normalize_question(question: str) -> str:
    translator = str.maketrans("", "", string.punctuation)
    normalized = question.lower().translate(translator)
    return re.sub(r"\s+", " ", normalized).strip()


def first_words_key(text: str, word_count: int = 12) -> str:
    return " ".join(normalize_question(text).split()[:word_count])


def clean_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
