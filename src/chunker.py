from __future__ import annotations

import re

from .utils import Chunk, clean_whitespace


ITEM_PATTERNS = {
    "1": "Item 1. Business",
    "1A": "Item 1A. Risk Factors",
    "1B": "Item 1B. Unresolved Staff Comments",
    "2": "Item 2. Properties",
    "3": "Item 3. Legal Proceedings",
    "7": "Item 7. Management's Discussion and Analysis",
    "7A": "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Item 8. Financial Statements and Supplementary Data",
}


class SectionAwareChunker:
    def __init__(
        self,
        target_chars: int = 15000,
        overlap_chars: int = 800,
        min_chunk_chars: int = 1000,
    ) -> None:
        self.target_chars = target_chars
        self.overlap_chars = overlap_chars
        self.min_chunk_chars = min_chunk_chars
        self.heading_regex = re.compile(
            r"(?im)^\s*item\s+(1a|1b|1|2|3|7a|7|8)\.?\s+(.{0,140})$"
        )

    def chunk(self, text: str) -> list[Chunk]:
        text = clean_whitespace(text)
        sections = self._find_sections(text)
        chunks: list[Chunk] = []

        if not sections:
            return self._split_section(text, "Full Filing", 0, "chunk")

        for section_index, (section_name, start, end) in enumerate(sections):
            section_text = text[start:end].strip()
            if len(section_text) < self.min_chunk_chars:
                continue
            chunks.extend(
                self._split_section(
                    section_text,
                    section_name,
                    start,
                    f"section_{section_index:02d}",
                )
            )
        return chunks

    def _find_sections(self, text: str) -> list[tuple[str, int, int]]:
        matches = []
        for match in self.heading_regex.finditer(text):
            item = match.group(1).upper()
            line = match.group(0).strip()
            if len(line) > 170:
                continue
            matches.append((ITEM_PATTERNS.get(item, f"Item {item}"), match.start()))

        if len(matches) < 2:
            return []

        deduped = self._prefer_later_repeated_headings(matches)
        sections = []
        for index, (section_name, start) in enumerate(deduped):
            end = deduped[index + 1][1] if index + 1 < len(deduped) else len(text)
            if end - start >= self.min_chunk_chars:
                sections.append((section_name, start, end))
        return sections

    def _prefer_later_repeated_headings(
        self,
        matches: list[tuple[str, int]],
    ) -> list[tuple[str, int]]:
        # SEC filings often include Item headings in the table of contents. If an item
        # appears multiple times, later occurrences are more likely to be the body.
        order = list(ITEM_PATTERNS.values())
        latest_by_section: dict[str, int] = {}
        for section_name, start in matches:
            latest_by_section[section_name] = start
        deduped = [(section, latest_by_section[section]) for section in order if section in latest_by_section]
        return sorted(deduped, key=lambda item: item[1])

    def _split_section(
        self,
        section_text: str,
        section_name: str,
        absolute_start: int,
        prefix: str,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        start = 0
        chunk_index = 0
        while start < len(section_text):
            end = min(start + self.target_chars, len(section_text))
            if end < len(section_text):
                paragraph_boundary = section_text.rfind("\n\n", start, end)
                sentence_boundary = section_text.rfind(". ", start, end)
                boundary = max(paragraph_boundary, sentence_boundary)
                if boundary > start + self.min_chunk_chars:
                    end = boundary + 1

            chunk_text = section_text[start:end].strip()
            if len(chunk_text) >= self.min_chunk_chars:
                chunks.append(
                    Chunk(
                        chunk_id=f"{prefix}_chunk_{chunk_index:03d}",
                        section=section_name,
                        text=chunk_text,
                        start_char=absolute_start + start,
                        end_char=absolute_start + end,
                    )
                )
                chunk_index += 1

            if end >= len(section_text):
                break
            start = max(0, end - self.overlap_chars)
        return chunks
