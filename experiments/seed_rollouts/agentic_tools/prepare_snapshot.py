#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage an in-region SEC EDGAR snapshot for the finance tool-calling sources.

Writes tickers.json, parsed company-submissions metadata for the current S&P 500, and any filing
texts named by the proof inventory. The FinanceSecSearchToolProvider reads these files before
falling back to SEC EDGAR.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("agentic-tools-snapshot")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
DEFAULT_SNAPSHOT = f"{PREFIX}/agentic_tools/sec_edgar_snapshot"
DEFAULT_INVENTORY = f"{PREFIX}/agentic_tools/inventory.json"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_SUBMISSIONS_FILE_URL = "https://data.sec.gov/submissions/{filename}"
SP500_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
USER_AGENT = "MarinSeedTasks research@marin.community"
RATE = 8.0


class RateLimiter:
    def __init__(self, rate: float):
        self.min_interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            if now < self.next_time:
                delay = self.next_time - now
                self.next_time += self.min_interval
            else:
                delay = 0.0
                self.next_time = now + self.min_interval
        if delay > 0:
            time.sleep(delay)


def _fetch(url: str, limiter: RateLimiter, *, retries: int = 3, timeout: float = 40.0) -> str:
    last: Exception | None = None
    for attempt in range(retries):
        limiter.wait()
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except Exception as error:
            last = error
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"fetch failed for {url}: {last}")


def _parse_filings_columns(columns: dict, cik: str, ticker: str) -> dict[str, dict]:
    filings = {}
    for acc, form, filing_date, report_date, primary_doc in zip(
        columns.get("accessionNumber", []),
        columns.get("form", []),
        columns.get("filingDate", []),
        columns.get("reportDate", []),
        columns.get("primaryDocument", []),
        strict=False,
    ):
        acc_nodash = str(acc).replace("-", "")
        filings[acc_nodash] = {
            "ticker": ticker,
            "cik": cik,
            "form": form,
            "filing_date": filing_date,
            "report_date": report_date,
            "accession_number": acc,
            "primary_document": primary_doc,
            "filing_url": f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{acc_nodash}/{primary_doc}",
        }
    return filings


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.chunks: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.chunks.append(data)


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    raw = "".join(parser.chunks)
    lines = (line.strip() for line in raw.splitlines())
    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
    return "\n".join(chunk for chunk in chunks if chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-root", default=DEFAULT_SNAPSHOT)
    parser.add_argument("--inventory", default=DEFAULT_INVENTORY)
    parser.add_argument("--skip-sp500", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    limiter = RateLimiter(RATE)
    root = StoragePath(args.snapshot_root)

    raw_tickers = _fetch(SEC_TICKERS_URL, limiter)
    with (root / "tickers.json").open("w") as stream:
        stream.write(raw_tickers)
    tickers_raw = json.loads(raw_tickers)
    lookup: dict[str, dict[str, str]] = {}
    for item in tickers_raw.values():
        if isinstance(item, dict) and item.get("ticker"):
            lookup[str(item["ticker"]).upper()] = {
                "cik": str(item["cik_str"]).zfill(10),
                "name": str(item.get("title") or ""),
            }
    log.info("Loaded %d tickers", len(lookup))

    tickers: set[str] = set()
    if not args.skip_sp500:
        try:
            csv_text = _fetch(SP500_URL, limiter)
            for row in csv.DictReader(io.StringIO(csv_text)):
                symbol = str(row.get("Symbol") or "").strip().upper().replace(".", "-")
                if symbol:
                    tickers.add(symbol)
        except Exception as error:
            log.warning("S&P 500 list fetch failed: %s", error)
    log.info("Prefetching submissions for %d S&P 500 tickers", len(tickers))

    def fetch_company(ticker: str) -> tuple[str, int]:
        info = lookup.get(ticker)
        if info is None:
            return ticker, 0
        cik = info["cik"]
        try:
            payload = json.loads(_fetch(SEC_SUBMISSIONS_URL.format(cik=cik), limiter))
            filings_data = payload.get("filings", {})
            filings = _parse_filings_columns(filings_data.get("recent", {}), cik, ticker)
            for ref in filings_data.get("files", []):
                filename = ref.get("name") if isinstance(ref, dict) else None
                if not filename:
                    continue
                extra = json.loads(_fetch(SEC_SUBMISSIONS_FILE_URL.format(filename=filename), limiter))
                filings.update(_parse_filings_columns(extra or {}, cik, ticker))
            relative = f"submissions/{cik}.json"
            with (root / relative).open("w") as stream:
                json.dump({"filings": filings}, stream)
            return ticker, len(filings)
        except Exception as error:
            log.warning("submissions failed for %s (%s): %s", ticker, cik, error)
            return ticker, 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch_company, sorted(tickers)))
    fetched = sum(1 for _, count in results if count)
    log.info("Stored submissions for %d/%d tickers", fetched, len(tickers))

    urls: list[str] = []
    try:
        inventory = json.loads(StoragePath(args.inventory).read_text())
        urls = [url for url in inventory.get("proof_sec_urls", []) if isinstance(url, str)]
    except Exception as error:
        log.warning("Could not read proof inventory %s: %s", args.inventory, error)
    log.info("Prefetching %d proof filing URLs", len(urls))
    pattern = re.compile(r"https?://www\.sec\.gov/Archives/edgar/data/(\d+)/(\d+)/([^?#]+)", re.IGNORECASE)

    def fetch_filing(url: str) -> bool:
        match = pattern.match(url)
        if not match:
            return False
        cik, accession, document = match.groups()
        relative = f"filings/{str(int(cik)).zfill(10)}/{accession}/{document.split('/')[-1]}.txt"
        try:
            text = _html_to_text(_fetch(url, limiter))
            if not text.strip():
                return False
            with (root / relative).open("w") as stream:
                stream.write(text)
            return True
        except Exception as error:
            log.warning("filing failed %s: %s", url, error)
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = list(pool.map(fetch_filing, urls))
    log.info("Stored %d/%d proof filenames", sum(downloaded), len(urls))
    log.info("SNAPSHOT_DONE root=%s tickers=%d proof_urls=%d", args.snapshot_root, fetched, len(urls))


if __name__ == "__main__":
    main()
