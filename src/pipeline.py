from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from tqdm import tqdm

from .chunker import SectionAwareChunker
from .config import Settings, load_settings
from .dataset_writer import JSONLDatasetWriter
from .llm_client import LLMClient
from .parser import FilingParser
from .qa_generator import QAGenerator
from .sec_fetcher import SECFetcher, metadata_for_local_file
from .utils import FinalQARow, first_words_key, normalize_question
from .verifier import QAVerifier


class QAPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()

    def run(
        self,
        ticker: str,
        company: str,
        target_count: int = 100,
        max_chunks: int | None = None,
        force_download: bool = False,
        output: Path | None = None,
        skip_fetch: bool = False,
        local_file: Path | None = None,
    ) -> dict[str, object]:
        metadata = self._load_or_fetch_filing(ticker, company, force_download, skip_fetch, local_file)
        parser = FilingParser()
        filing_text = parser.parse_file(metadata.local_path)
        processed_path = self.settings.processed_dir / f"{ticker.upper()}_parsed_10k.txt"
        processed_path.write_text(filing_text, encoding="utf-8")

        chunker = SectionAwareChunker()
        chunks = chunker.chunk(filing_text)
        if max_chunks:
            chunks = chunks[:max_chunks]

        llm_client = LLMClient(self.settings)
        generator = QAGenerator(self.settings, llm_client)
        verifier = QAVerifier(self.settings, llm_client)

        rows: list[FinalQARow] = []
        seen_questions: set[str] = set()
        seen_prefixes: set[str] = set()
        candidates_generated = 0
        discarded = 0
        chunks_processed = 0

        for chunk in tqdm(chunks, desc="Generating and verifying QA pairs"):
            if len(rows) >= target_count:
                break
            chunks_processed += 1
            candidates = generator.generate(chunk)
            candidates_generated += len(candidates)
            for candidate in candidates:
                if len(rows) >= target_count:
                    break
                normalized = normalize_question(candidate.question)
                prefix = first_words_key(candidate.question)
                if normalized in seen_questions or prefix in seen_prefixes:
                    discarded += 1
                    continue
                verification, source_passage = verifier.verify(candidate, chunk)
                if not verification or not source_passage:
                    discarded += 1
                    continue
                seen_questions.add(normalized)
                seen_prefixes.add(prefix)
                rows.append(
                    FinalQARow(
                        id=f"{ticker.upper()}-{uuid4().hex[:12]}",
                        company=metadata.company,
                        ticker=metadata.ticker,
                        filing_year=metadata.filing_year,
                        filing_url=metadata.filing_url,
                        section=chunk.section,
                        question=candidate.question,
                        ground_truth_answer=candidate.ground_truth_answer,
                        source_passage=source_passage,
                        question_type=candidate.question_type,
                        difficulty=candidate.difficulty,
                        verification=verification,
                    )
                )

        output_path = output or self.settings.output_dir / f"{ticker.upper()}_10k_qa_dataset.jsonl"
        writer = JSONLDatasetWriter()
        written = writer.write(rows[:target_count], output_path)

        return {
            "company": metadata.company,
            "ticker": metadata.ticker,
            "filing_url": metadata.filing_url,
            "chunks_processed": chunks_processed,
            "candidates_generated": candidates_generated,
            "verified_kept": written,
            "discarded_count": discarded + max(0, len(rows) - written),
            "output_path": str(output_path),
            "processed_text_path": str(processed_path),
        }

    def _load_or_fetch_filing(
        self,
        ticker: str,
        company: str,
        force_download: bool,
        skip_fetch: bool,
        local_file: Path | None,
    ):
        if skip_fetch:
            if not local_file:
                raise ValueError("--local-file is required when --skip-fetch is used")
            if not local_file.exists():
                raise FileNotFoundError(local_file)
            return metadata_for_local_file(local_file, ticker, company)
        return SECFetcher(self.settings).fetch_latest_10k(ticker, company, force_download)
