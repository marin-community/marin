# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Host tool providers for the NeMo-Gym finance_sec_search resource server.

Tools and prompts follow NVIDIA-NeMo/Gym at a1cc480b10fdb7e78c6e009057bf59959b32f613
(``resources_servers/finance_sec_search``). Searches read a staged in-region SEC snapshot when
present and fetch from SEC EDGAR otherwise; retrieval uses the attempt's policy model.
"""

from __future__ import annotations

import asyncio
import json
import re
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from pydantic import JsonValue
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import FunctionDefinition, ProviderRequirement

from rolloutengine.harness.shell import ToolCallResult, ToolContext, ToolProviderSession

FINANCE_SEC_SEARCH_INTERFACE = "nemo-gym:finance_sec_search"
SEC_USER_AGENT = "MarinSeedTasks research@marin.community"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_SUBMISSIONS_FILE_URL = "https://data.sec.gov/submissions/{filename}"
MAX_FILING_RESULTS = 200
KEY_PATTERN = re.compile(r"\{\{([^{}]+)\}\}")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SEC_ARCHIVE_PATTERN = re.compile(
    r"https?://www\.sec\.gov/Archives/edgar/data/(\d+)/(\d+)/([^?#]+)", re.IGNORECASE
)
RETRIEVAL_SYSTEM_PROMPT = (
    "You are a document analysis assistant. Answer based ONLY on the document text provided. "
    "If the information is not present, state that clearly — do NOT guess or fabricate numbers."
)

_FINANCE_TOOL_SPECS = json.loads(
    "[{\"name\": \"sec_filing_search\", \"description\": \"Search SEC EDGAR for company filings by stock ticker symbol. Returns filing metadata entries (sorted by filing date, most recent first), including filing_url, form type, and report_date. It does not contain the full text of the filing. Use form_types, start_date, and end_date to narrow results.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"ticker\": {\"type\": \"string\", \"description\": \"Stock ticker symbol (e.g., 'AAPL', 'MSFT', 'NVDA')\"}, \"form_types\": {\"type\": \"array\", \"description\": \"(optional) Limits search to specific EDGAR form types (e.g., ['10-K'], ['10-Q', '8-K']). Default: all form types.\", \"items\": {\"type\": \"string\"}}, \"start_date\": {\"type\": \"string\", \"description\": \"(optional) Filter filings on or after this date (YYYY-MM-DD)\"}, \"end_date\": {\"type\": \"string\", \"description\": \"(optional) Filter filings on or before this date (YYYY-MM-DD)\"}}, \"required\": [\"ticker\"]}, \"strict\": false}, {\"name\": \"parse_html_page\", \"description\": \"This tool is used to parse the contents of an HTML page and save it to the agent's data storage system. The tool will retrieve the HTML page from the URL provided, then parse it from HTML to plain text. Finally, it will save it to the agent's data storage system under the key provided. You can use the retrieve_information tool to later retrieve information about the stored page.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"url\": {\"type\": \"string\", \"description\": \"The URL of the HTML page to parse\"}, \"key\": {\"type\": \"string\", \"description\": \"The key to use when saving the result in the conversation's data storage.\"}}, \"required\": [\"url\", \"key\"]}, \"strict\": false}, {\"name\": \"retrieve_information\", \"description\": \"This tool allows you to retrieve data from previously saved documents from the agent's data storage system, by applying an LLM prompt to the stored document.\\n\\nTo use the tool, you will need to provide a prompt. This prompt will include both the query to be sent to the LLM, as well as the keys of files you have previously saved to the data storage system.\\n\\nFor example, if you want to analyze data stored under the key \\\"financial_report\\\", your prompt should look like the following:\\n\\\"Analyze the following financial report and extract the revenue figures: {{financial_report}}\\\"\\n\\nThe {{key_name}} will be replaced with the full text of the document stored under that key before the query is sent.\\n\\nIMPORTANT: Your prompt MUST include at least one key from the data storage using this exact format: {{key_name}}. If you don't use this exact format with double braces, the tool will fail to retrieve the information.\\n\\nYou can also optionally only pass *a portion* of each document to the LLM, rather than the entire document. This can be used to avoid token limit errors or improve efficiency. To do so, use the input_character_ranges parameter to specify which portions of documents to extract. For example, if \\\"financial_report\\\" contains \\\"Annual Report 2023\\\" and you specify:  [{\\\"key\\\": \\\"financial_report\\\", \\\"start\\\": 1, \\\"end\\\": 6}], then only \\\"nnual\\\" will be inserted into the prompt (characters 1 through 5, as end is exclusive).\", \"parameters\": {\"type\": \"object\", \"properties\": {\"prompt\": {\"type\": \"string\", \"description\": \"The prompt that will be passed to the LLM. You MUST include at least one data storage key in the format {{key_name}} - for example: 'Summarize this 10-K filing: {{company_10k}}'. The content stored under each key will replace the {{key_name}} placeholder.\"}, \"input_character_ranges\": {\"type\": \"array\", \"description\": \"An optional list of character range specifications for extracting only portions of documents. Each object should have 'key' (the document key), 'start' (start character index, inclusive), and 'end' (end character index, exclusive). By default, the full document is used if this parameter is not provided or if a key is not included in the list.\", \"items\": {\"type\": \"object\", \"properties\": {\"key\": {\"type\": \"string\", \"description\": \"The document key from data storage\"}, \"start\": {\"type\": \"integer\", \"description\": \"The starting character index (inclusive)\"}, \"end\": {\"type\": \"integer\", \"description\": \"The ending character index (exclusive)\"}}, \"required\": [\"key\", \"start\", \"end\"]}}}, \"required\": [\"prompt\"]}, \"strict\": false}]"
)

_FINAL_TOOL_SPEC = json.loads(
    "{\"name\": \"submit_final_result\", \"description\": \"Submits the final answer to the user. You should include your final answer, as well as any necessary reasoning, justification, calculations, and explanation. Finally, you should provide any sources used to answer the question. You MUST use this tool to submit your final result. The user will not see your response if you do not use this tool to submit. You will not be able to continue working after this tool is called; the conversation will be ended.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"final_result\": {\"type\": \"string\", \"description\": \"The final result to submit to the agent\"}}, \"required\": [\"final_result\"]}, \"strict\": false}"
)

FINANCE_INTERACTION_TOOLS: tuple[FunctionDefinition, ...] = tuple(
    FunctionDefinition(
        name=spec["name"],
        description=spec["description"],
        parameters=spec["parameters"],
        strict=spec["strict"],
    )
    for spec in _FINANCE_TOOL_SPECS
)
FINANCE_FINAL_TOOL = FunctionDefinition(
    name=_FINAL_TOOL_SPEC["name"],
    description=_FINAL_TOOL_SPEC["description"],
    parameters=_FINAL_TOOL_SPEC["parameters"],
    strict=_FINAL_TOOL_SPEC["strict"],
)
MAX_STORED_DOCUMENT_CHARS = 4_000_000


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        lines = (line.strip() for line in raw.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        return "\n".join(chunk for chunk in chunks if chunk)


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


def _fetch_text(url: str, *, timeout: float = 30.0) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": SEC_USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _parse_filings_columns(columns: dict[str, Any], cik: str, ticker: str) -> dict[str, dict[str, Any]]:
    filings: dict[str, dict[str, Any]] = {}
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
            "filing_url": (
                f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{acc_nodash}/{primary_doc}"
            ),
        }
    return filings


def _parse_submissions(payload: dict[str, Any], cik: str, ticker: str) -> dict[str, dict[str, Any]]:
    filings_data = payload.get("filings", {})
    recent = filings_data.get("recent", {})
    return _parse_filings_columns(recent, cik, ticker)


def _load_tickers(raw: Any) -> dict[str, dict[str, str]]:
    if isinstance(raw, dict) and "tickers" in raw and isinstance(raw["tickers"], dict):
        raw = raw["tickers"]
    tickers: dict[str, dict[str, str]] = {}
    if not isinstance(raw, dict):
        return tickers
    for item in raw.values():
        if not isinstance(item, dict):
            continue
        ticker = item.get("ticker")
        if not isinstance(ticker, str):
            continue
        cik = item.get("cik") if item.get("cik") is not None else item.get("cik_str")
        name = item.get("title") if item.get("title") is not None else item.get("name")
        if cik is None or not isinstance(name, str):
            continue
        tickers[ticker.upper()] = {"cik": str(cik).zfill(10), "name": name}
    return tickers


def _read_snapshot_json(snapshot_root: str, relative: str) -> Any | None:
    path = StoragePath(snapshot_root) / relative
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text())
    except Exception:
        return None


class _FinanceSession:
    def __init__(
        self,
        *,
        snapshot_root: str,
        max_end_date: str | None,
        client: Any | None,
        model: str | None,
    ) -> None:
        self.snapshot_root = snapshot_root
        self.max_end_date = max_end_date
        self.client = client
        self.model = model
        self.storage: dict[str, str] = {}
        self.filings_by_cik: dict[str, dict[str, dict[str, Any]]] = {}
        self._tickers: dict[str, dict[str, str]] | None = None
        self._lock = asyncio.Lock()

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        try:
            if name == "sec_filing_search":
                return ToolCallResult(await asyncio.to_thread(self._sec_filing_search, arguments))
            if name == "parse_html_page":
                return ToolCallResult(await asyncio.to_thread(self._parse_html_page, arguments))
            if name == "retrieve_information":
                return ToolCallResult(await self._retrieve_information(arguments))
        except Exception as error:  # Tool failures are observations, not attempt failures.
            return ToolCallResult(str(error))
        return ToolCallResult(f"Unknown tool: {name}")

    async def close(self) -> None:
        return None

    def _ticker_table(self) -> dict[str, dict[str, str]]:
        if self._tickers is None:
            raw = _read_snapshot_json(self.snapshot_root, "tickers.json")
            if raw is None:
                raw = json.loads(_fetch_text(SEC_TICKERS_URL))
            self._tickers = _load_tickers(raw)
        return self._tickers

    def _clamp_dates(self, start_date: str | None, end_date: str | None) -> tuple[str, str]:
        if end_date is not None and not DATE_PATTERN.match(end_date):
            raise ValueError(f"Invalid end_date format: '{end_date}'. Expected YYYY-MM-DD.")
        if start_date is not None and not DATE_PATTERN.match(start_date):
            raise ValueError(f"Invalid start_date format: '{start_date}'. Expected YYYY-MM-DD.")
        if end_date and self.max_end_date and end_date > self.max_end_date:
            end_date = self.max_end_date
        if not end_date and self.max_end_date:
            end_date = self.max_end_date
        return start_date or "1900-01-01", end_date or "9999-12-31"

    def _normalize_form_types(self, raw: JsonValue) -> list[str] | None:
        if raw is None:
            return None
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return [raw]
        if isinstance(raw, list):
            return [str(item) for item in raw]
        raise ValueError("form_types must be an array of strings")

    def _filings(self, cik_padded: str, ticker: str) -> dict[str, dict[str, Any]]:
        if cik_padded in self.filings_by_cik:
            return self.filings_by_cik[cik_padded]
        snapshot = _read_snapshot_json(self.snapshot_root, f"submissions/{cik_padded}.json")
        if isinstance(snapshot, dict):
            filings = snapshot.get("filings") if isinstance(snapshot.get("filings"), dict) else snapshot
            if isinstance(filings, dict):
                self.filings_by_cik[cik_padded] = filings
                return filings
        payload = json.loads(_fetch_text(SEC_SUBMISSIONS_URL.format(cik=cik_padded)))
        filings = _parse_submissions(payload, cik_padded, ticker)
        for ref in payload.get("filings", {}).get("files", []):
            filename = ref.get("name", "") if isinstance(ref, dict) else ""
            if not filename:
                continue
            extra = json.loads(_fetch_text(SEC_SUBMISSIONS_FILE_URL.format(filename=filename)))
            filings.update(_parse_filings_columns(extra, cik_padded, ticker))
        self.filings_by_cik[cik_padded] = filings
        return filings

    def _sec_filing_search(self, arguments: dict[str, JsonValue]) -> str:
        ticker = arguments.get("ticker")
        if not isinstance(ticker, str) or not ticker.strip():
            return json.dumps({"error": "ticker is required."})
        query = ticker.strip().upper()
        company = self._ticker_table().get(query)
        if company is None:
            return json.dumps(
                {
                    "error": f"No company found for ticker '{ticker}'",
                    "suggestion": (
                        "Use the exact stock ticker symbol (e.g., 'AAPL' for Apple, 'MSFT' for Microsoft). "
                        "Note: only companies listed at https://www.sec.gov/files/company_tickers.json are supported."
                    ),
                }
            )
        form_types = self._normalize_form_types(arguments.get("form_types"))
        start_date, end_date = self._clamp_dates(
            arguments.get("start_date") if isinstance(arguments.get("start_date"), str) else None,
            arguments.get("end_date") if isinstance(arguments.get("end_date"), str) else None,
        )
        filings = self._filings(company["cik"], query)
        results = []
        for filing in filings.values():
            if form_types and filing.get("form") not in form_types:
                continue
            filing_date = str(filing.get("filing_date") or "")
            if start_date and filing_date < start_date:
                continue
            if end_date and filing_date > end_date:
                continue
            results.append(
                {
                    "ticker": query,
                    "company_name": company["name"],
                    "form": filing.get("form", ""),
                    "filing_date": filing_date,
                    "report_date": filing.get("report_date", ""),
                    "accession_number": filing.get("accession_number", ""),
                    "filing_url": filing.get("filing_url", ""),
                }
            )
        results.sort(key=lambda item: item["filing_date"], reverse=True)
        results = results[:MAX_FILING_RESULTS]
        if not results:
            filters = []
            if form_types:
                filters.append(f"form types {form_types}")
            if arguments.get("start_date"):
                filters.append(f"start_date={arguments['start_date']}")
            if arguments.get("end_date"):
                filters.append(f"end_date={arguments['end_date']}")
            filter_msg = f" with {', '.join(filters)}" if filters else ""
            return json.dumps(
                {
                    "error": f"No filings found for '{ticker}'{filter_msg}",
                    "suggestion": (
                        "Try broadening your search: remove form_types filter, widen the date range, or check "
                        "the ticker symbol."
                    ),
                }
            )
        return json.dumps(results, indent=2)

    def _fetch_filing_text(self, url: str) -> str:
        match = SEC_ARCHIVE_PATTERN.match(url)
        if match:
            cik, accession, document = match.groups()
            document = document.split("/")[-1]
            relative = f"filings/{str(int(cik)).zfill(10)}/{accession}/{document}.txt"
            path = StoragePath(self.snapshot_root) / relative
            try:
                if path.exists():
                    return path.read_text()
            except Exception:
                pass
        html = _fetch_text(url)
        text = _html_to_text(html)
        if not text.strip():
            raise ValueError("Filing content was empty after parsing.")
        return text

    def _parse_html_page(self, arguments: dict[str, JsonValue]) -> str:
        url = arguments.get("url")
        key = arguments.get("key")
        if not isinstance(url, str) or not url:
            return "ERROR: url is required."
        if not isinstance(key, str) or not key:
            return "ERROR: key is required."
        try:
            text = self._fetch_filing_text(url)
        except Exception as error:
            return str(error)
        if len(text) > MAX_STORED_DOCUMENT_CHARS:
            text = text[:MAX_STORED_DOCUMENT_CHARS] + "\n...[document truncated]..."
        prefix = ""
        if key in self.storage:
            prefix = "WARNING: The key already exists in the data storage. The new result overwrites the old one.\n"
        self.storage[key] = text
        keys_list = "\n".join(self.storage.keys())
        return (
            f"{prefix}SUCCESS: The result has been saved to the data storage under the key: {key}.\n"
            f"The data_storage currently contains the following keys:\n{keys_list}\n"
        )

    async def _retrieve_information(self, arguments: dict[str, JsonValue]) -> str:
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            return "ERROR: prompt is required."
        keys = KEY_PATTERN.findall(prompt)
        if not keys:
            return (
                "ERROR: Your prompt must include at least one key from data storage in the format {{key_name}}. "
                "Please try again with the correct format. You can add documents to the data storage with "
                "parse_html_page."
            )
        for key in keys:
            if key not in self.storage:
                available = ", ".join(self.storage.keys()) if self.storage else ""
                return (
                    f"ERROR: The key '{key}' was not found in the data storage. Available keys are: {available}. "
                    "Use the parse_html_page tool to add keys to the data storage."
                )
        ranges: dict[str, tuple[int, int]] = {}
        raw_ranges = arguments.get("input_character_ranges")
        if isinstance(raw_ranges, list):
            for item in raw_ranges:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("key"), str)
                    and isinstance(item.get("start"), int)
                    and isinstance(item.get("end"), int)
                ):
                    ranges[item["key"]] = (item["start"], item["end"])
        final_prompt = prompt
        for key in keys:
            content = self.storage[key]
            if key in ranges:
                start, end = ranges[key]
                content = content[start:end]
            final_prompt = final_prompt.replace("{{" + key + "}}", content)
        if self.client is None or not self.model:
            return "ERROR: Retrieval model not configured. Set retrieval_model_server in config."
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": RETRIEVAL_SYSTEM_PROMPT},
                    {"role": "user", "content": final_prompt},
                ],
                max_tokens=8192,
                temperature=0.0,
            )
            if not getattr(response, "choices", None):
                return "ERROR: Retrieval LLM returned no output."
            message = response.choices[0].message
            text = getattr(message, "content", None) or getattr(message, "reasoning_content", None) or ""
            if not str(text).strip():
                return "ERROR: Retrieval LLM returned no output."
            return str(text)
        except Exception as error:
            return f"ERROR: Retrieval LLM call failed: {error}"


@dataclass(frozen=True)
class FinanceSecSearchToolProvider:
    """Serve the finance_sec_search tool interface from a staged SEC snapshot and live EDGAR."""

    client: Any | None = None
    model: str | None = None

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return FINANCE_INTERACTION_TOOLS

    async def open(self, context: ToolContext) -> ToolProviderSession:
        state = context.requirement.initial_state
        if not isinstance(state, dict):
            state = {}
        snapshot_root = state.get("snapshot_root")
        if not isinstance(snapshot_root, str) or not snapshot_root:
            raise ValueError("finance_sec_search requires initial_state.snapshot_root")
        max_end_date = state.get("max_end_date")
        if max_end_date is not None and not isinstance(max_end_date, str):
            raise ValueError("finance_sec_search max_end_date must be a string")
        return _FinanceSession(
            snapshot_root=snapshot_root,
            max_end_date=max_end_date,
            client=self.client,
            model=self.model,
        )
