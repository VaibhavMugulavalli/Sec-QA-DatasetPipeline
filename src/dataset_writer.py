from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from .utils import FinalQARow, first_words_key, normalize_question


class JSONLDatasetWriter:
    def __init__(self) -> None:
        self.seen_questions: set[str] = set()
        self.seen_prefixes: set[str] = set()

    def dedupe(self, rows: list[FinalQARow]) -> list[FinalQARow]:
        kept: list[FinalQARow] = []
        for row in rows:
            normalized = normalize_question(row.question)
            prefix = first_words_key(row.question)
            if normalized in self.seen_questions or prefix in self.seen_prefixes:
                continue
            self.seen_questions.add(normalized)
            self.seen_prefixes.add(prefix)
            kept.append(row)
        return kept

    def write(self, rows: list[FinalQARow], output_path: Path) -> int:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        valid_rows = []
        for row in self.dedupe(rows):
            try:
                valid_rows.append(FinalQARow.model_validate(row.model_dump()))
            except ValidationError:
                continue

        with output_path.open("w", encoding="utf-8") as handle:
            for row in valid_rows:
                handle.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")
        return len(valid_rows)
