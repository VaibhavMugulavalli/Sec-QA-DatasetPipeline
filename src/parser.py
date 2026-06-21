from __future__ import annotations

import html
import re
from pathlib import Path

from bs4 import BeautifulSoup

from .utils import clean_whitespace


class FilingParser:
    def parse_file(self, path: Path) -> str:
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="ignore")
        return self.parse_text(text)

    def parse_text(self, content: str) -> str:
        if self._looks_like_html(content):
            return self._parse_html(content)
        return self._clean_plain_text(content)

    def _looks_like_html(self, content: str) -> bool:
        sample = content[:5000].lower()
        return "<html" in sample or "<document" in sample or "<ix:" in sample or "<xbrl" in sample

    def _parse_html(self, content: str) -> str:
        soup = BeautifulSoup(content, "lxml")
        for tag in soup(["script", "style", "noscript", "meta", "link"]):
            tag.decompose()
        for hidden in soup.select('[style*="display:none"], [style*="display: none"]'):
            hidden.decompose()
        text = soup.get_text("\n")
        return self._clean_plain_text(text)

    def _clean_plain_text(self, text: str) -> str:
        text = html.unescape(text)
        text = self._repair_common_mojibake(text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = []
        previous_blank = False
        for raw_line in text.split("\n"):
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                if not previous_blank:
                    lines.append("")
                previous_blank = True
                continue
            previous_blank = False
            lines.append(line)
        return clean_whitespace("\n".join(lines))

    def _repair_common_mojibake(self, text: str) -> str:
        replacements = {
            "â€™": "'",
            "â€˜": "'",
            "â€œ": '"',
            "â€": '"',
            "â€": '"',
            "â€“": "-",
            "â€”": "-",
            "Â®": "",
            "Â©": "",
            "Â": "",
            "â„¢": "",
        }
        for bad, good in replacements.items():
            text = text.replace(bad, good)
        return text
