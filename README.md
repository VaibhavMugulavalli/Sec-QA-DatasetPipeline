# Caliper Labs SEC 10-K QA Dataset Pipeline

## Summary

This project generates a verified JSONL question-answer dataset from a recent SEC EDGAR 10-K filing. It downloads or loads a filing, parses SEC HTML/XBRL into text, chunks the filing by 10-K sections, asks an external LLM to generate candidate QA pairs, verifies each answer with a separate LLM pass, discards unsupported rows, and writes the final dataset as JSONL.

The implementation is Python-first, Windows-friendly, provider-agnostic, and intentionally lightweight. It uses the OpenAI-compatible `/chat/completions` API shape so the same code can run with OpenAI, Groq, OpenRouter, Together, or similar providers.

## Pipeline Flow

```text
SEC EDGAR 10-K
  -> fetch/cache raw filing
  -> parse HTML/XBRL/text
  -> section-aware chunking
  -> LLM QA generation
  -> LLM verification
  -> dedupe and schema validation
  -> JSONL dataset
```

## Architecture

```text
src/
  config.py           environment and project paths
  sec_fetcher.py      SEC ticker lookup, latest 10-K discovery, raw filing cache
  parser.py           SEC HTML/XBRL/plain-text cleanup
  chunker.py          Item-aware 10-K section detection and overlap chunking
  llm_client.py       provider-agnostic OpenAI-compatible chat client
  qa_generator.py     candidate QA generation from chunks
  verifier.py         independent support/confidence verification
  dataset_writer.py   JSONL writing, schema validation, deduplication
  pipeline.py         end-to-end orchestration
  utils.py            shared Pydantic models and parsing helpers

prompts/
  qa_generation_prompt.txt
  verification_prompt.txt
```

### Design Rationale

`sec_fetcher.py` isolates SEC EDGAR access so downloading can be swapped for local cached files. The raw filing is saved under `data/raw/` for reproducibility.

`parser.py` handles SEC formatting noise separately because filings mix HTML, inline XBRL, tables, symbols, and inconsistent whitespace.

`chunker.py` preserves financial context by detecting major 10-K items such as Item 1, Item 1A, Item 7, Item 7A, and Item 8. Long sections are split into overlapping passages large enough to preserve meaning but small enough for LLM context windows.

`llm_client.py` keeps the model/provider layer replaceable. It reads API key, base URL, model, timeout, and temperatures from environment variables and calls the OpenAI-compatible chat completions endpoint with `requests`.

`qa_generator.py` asks for structured JSON candidate rows and validates them with Pydantic. The prompt requires grounded answers, source passages, and a mix of fact extraction, numeric calculation, comparison, and multi-step reasoning.

`verifier.py` is the quality-control layer. It maps the claimed source passage back to the chunk, runs an independent support check, and keeps only rows with `supported=true` and confidence at least `0.75`.

`dataset_writer.py` performs final schema validation, lightweight question deduplication, and JSONL writing.

`pipeline.py` wires these modules together while keeping each component testable and easy to replace.

## Setup on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```


## Environment

OpenAI-compatible default:

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
SEC_USER_AGENT=CaliperLabsAssignment/1.0 your_email@example.com
```

Groq example:

```env
LLM_API_KEY=your_groq_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
LLM_TIMEOUT_SECONDS=120
LLM_GENERATION_TEMPERATURE=0.2
LLM_VERIFICATION_TEMPERATURE=0.0
SEC_USER_AGENT=CaliperLabsAssignment/1.0 your_email@example.com
```

Use a descriptive `SEC_USER_AGENT`; SEC asks automated clients to identify themselves.

## Usage

Generate a verified Apple dataset:

```powershell
python run_pipeline.py --ticker AAPL --company "Apple Inc." --target-count 100
```

Rate-limit-friendly Groq run:

```powershell
python run_pipeline.py --ticker AAPL --company "Apple Inc." --target-count 10 --max-chunks 2
```

Other examples:

```powershell
python run_pipeline.py --ticker MSFT --company "Microsoft Corporation" --target-count 100 --max-chunks 30
python run_pipeline.py --ticker NVDA --company "NVIDIA Corporation" --force-download
python run_pipeline.py --ticker AAPL --company "Apple Inc." --skip-fetch --local-file data\raw\aapl_10k.htm
python run_pipeline.py --ticker AAPL --company "Apple Inc." --output data\output\aapl_verified.jsonl
```

The default output path is:

```text
data/output/{TICKER}_10k_qa_dataset.jsonl
```

## Output Schema

Each JSONL row has this shape:

```json
{
  "id": "AAPL-unique_id",
  "company": "Apple Inc.",
  "ticker": "AAPL",
  "filing_year": "2025",
  "filing_url": "https://www.sec.gov/Archives/...",
  "section": "Item 7. Management's Discussion and Analysis",
  "question": "Question text",
  "ground_truth_answer": "Answer text",
  "source_passage": "Supporting passage from the filing",
  "question_type": "fact_extraction",
  "difficulty": "easy",
  "verification": {
    "supported": true,
    "confidence": 0.91,
    "rationale": "Short explanation"
  }
}
```

Only supported rows are written to the final dataset.

## Verification Rules

A candidate is kept only when:

- question, answer, and source passage are non-empty
- the source passage is found in or safely mapped back to the original chunk
- the verifier returns `supported=true`
- verifier confidence is at least `0.75`
- the question is not a duplicate or near-duplicate

Unsupported, hallucinated, partially supported, vague, or malformed QA pairs are discarded.

## Sample Output

`data/output/AAPL_10k_qa_dataset.jsonl`,  is generated output from local runs.

To generate the required 100 verified pairs, set `.env` with a working LLM API key and run:

```powershell
python run_pipeline.py --ticker AAPL --company "Apple Inc." --target-count 100
```

## Known Limitations

- LLM verification is not perfect.
- SEC filings have noisy and inconsistent formatting.
- Numeric reasoning over dense tables may need deterministic validators.
- API rate limits can slow generation and verification.
- Source passage extraction can be imperfect in badly formatted filings.
- Deduplication is lightweight and does not use embeddings.

## Scaling Note

To scale to multiple filings or 1000+ QA pairs:

- batch by ticker and fiscal year
- cache raw filings, parsed text, and chunks
- parallelize generation and verification with rate-limit-aware workers
- add deterministic numeric validators for table-heavy questions
- write datasets to JSONL for streaming and Parquet for analytics
- add human spot-checking or adjudication for benchmark-grade releases
- add embedding similarity or NLI verification as a second filter
- track accession number, section, chunk id, and character offsets for provenance
