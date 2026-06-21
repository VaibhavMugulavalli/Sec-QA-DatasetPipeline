from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

from .config import Settings
from .utils import FilingMetadata, ensure_dir


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


class SECFetchError(RuntimeError):
    pass


class SECFetcher:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.raw_dir = ensure_dir(settings.raw_dir)
        self.headers = {
            "User-Agent": settings.sec_user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Host": "www.sec.gov",
        }

    def fetch_latest_10k(
        self,
        ticker: str,
        company: str,
        force_download: bool = False,
    ) -> FilingMetadata:
        ticker = ticker.upper()
        cached_metadata = self.raw_dir / f"{ticker}_latest_10k_metadata.json"
        if cached_metadata.exists() and not force_download:
            metadata = FilingMetadata.model_validate_json(cached_metadata.read_text(encoding="utf-8"))
            if metadata.local_path.exists():
                return metadata

        cik = self._lookup_cik(ticker)
        filing = self._latest_10k_from_submissions(cik)
        accession = filing["accessionNumber"]
        accession_path = accession.replace("-", "")
        document = filing["primaryDocument"]
        filing_url = SEC_ARCHIVES_URL.format(cik=int(cik), accession=accession_path, document=document)
        local_path = self.raw_dir / f"{ticker}_{accession_path}_{document}"

        if not local_path.exists() or force_download:
            response = requests.get(filing_url, headers=self.headers, timeout=60)
            if response.status_code >= 400:
                raise SECFetchError(f"SEC filing download failed: {response.status_code} {filing_url}")
            local_path.write_bytes(response.content)

        metadata = FilingMetadata(
            company=company,
            ticker=ticker,
            filing_year=(filing.get("reportDate") or filing.get("filingDate") or "")[:4],
            filing_url=filing_url,
            accession_number=accession,
            local_path=local_path,
        )
        cached_metadata.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        return metadata

    def _lookup_cik(self, ticker: str) -> int:
        cache_path = self.raw_dir / "sec_company_tickers.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            response = requests.get(SEC_TICKERS_URL, headers=self.headers, timeout=60)
            if response.status_code >= 400:
                raise SECFetchError(f"SEC ticker lookup failed: {response.status_code}")
            data = response.json()
            cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        for item in data.values():
            if item.get("ticker", "").upper() == ticker.upper():
                return int(item["cik_str"])
        raise SECFetchError(f"Could not find CIK for ticker {ticker}")

    def _latest_10k_from_submissions(self, cik: int) -> dict[str, Any]:
        url = SEC_SUBMISSIONS_URL.format(cik=cik)
        headers = dict(self.headers)
        headers["Host"] = "data.sec.gov"
        response = requests.get(url, headers=headers, timeout=60)
        if response.status_code >= 400:
            raise SECFetchError(f"SEC submissions lookup failed: {response.status_code}")

        filings = response.json().get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        for index, form in enumerate(forms):
            if form == "10-K":
                return {key: values[index] for key, values in filings.items()}
        raise SECFetchError("No recent 10-K found in SEC submissions feed")


def metadata_for_local_file(
    local_file: Path,
    ticker: str,
    company: str,
    filing_year: str = "unknown",
) -> FilingMetadata:
    return FilingMetadata(
        company=company,
        ticker=ticker.upper(),
        filing_year=filing_year,
        filing_url=f"local://{local_file.resolve()}",
        accession_number=None,
        local_path=local_file,
    )
