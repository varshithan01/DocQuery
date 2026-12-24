from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "eval_public"
CASES_PATH = EVALUATION_DIR / "qa_pairs.json"
RESULTS_PATH = EVALUATION_DIR / "results.json"
README_PATH = ROOT / "README.md"
TABLE_START = "<!-- EVALUATION_RESULTS_START -->"
TABLE_END = "<!-- EVALUATION_RESULTS_END -->"
MAX_DOCUMENT_CHARS = 12_000
REFUSAL = "I could not find that in the provided documents."
SOURCES = {
    "mars_facts.txt": "https://science.nasa.gov/mars/facts/",
    "earth_facts.txt": "https://science.nasa.gov/earth/facts/",
    "jupiter_facts.txt": "https://science.nasa.gov/jupiter/jupiter-facts/",
}
STRATEGIES = (
    ("Vector only", "vector", False),
    ("Hybrid (no reranker)", "hybrid", False),
    ("Hybrid + cross-encoder reranker", "hybrid", True),
)
TOKEN_RE = re.compile(r"[a-z0-9]+")
CITATION_RE = re.compile(r"\[(\d+)\]")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "with",
}


class PublicPageText(HTMLParser):
    """Extract readable main/article text without copying navigation or page chrome."""

    excluded = {"aside", "button", "footer", "header", "nav", "script", "style", "svg"}
    boundaries = {"br", "h1", "h2", "h3", "h4", "li", "p", "section"}
    void_tags = {
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._fallback: list[str] = []
        self._main: list[str] = []
        self._excluded_depth = 0
        self._main_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._excluded_depth:
            if tag not in self.void_tags:
                self._excluded_depth += 1
            return
        if tag in self.excluded:
            self._excluded_depth = 1
            return
        if tag in {"main", "article"}:
            self._main_depth += 1
        if tag in self.boundaries:
            self._fallback.append("\n")
            if self._main_depth:
                self._main.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._excluded_depth:
            if tag not in self.void_tags:
                self._excluded_depth -= 1
            return
        if tag in {"main", "article"} and self._main_depth:
            self._main_depth -= 1
        if tag in self.boundaries:
            self._fallback.append("\n")
            if self._main_depth:
                self._main.append("\n")

    def handle_data(self, data: str) -> None:
        if self._excluded_depth:
            return
        cleaned = " ".join(data.split())
        if cleaned:
            self._fallback.append(cleaned + " ")
            if self._main_depth:
                self._main.append(cleaned + " ")

    def text(self) -> str:
        raw = "".join(self._main if self._main else self._fallback)
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


@dataclass(frozen=True)
class Question:
    id: str
    document: str
    question: str
    answer: str | None
    evidence_terms: tuple[str, ...]


@dataclass
class StrategyMetrics:
    name: str
    answerable: int
    unanswerable: int
    hits: int = 0
    reciprocal_ranks: list[float] = field(default_factory=list)
    search_ms: list[float] = field(default_factory=list)
    answer_ms: list[float] = field(default_factory=list)
    supported_sentences: int = 0
    factual_sentences: int = 0
    correct_refusals: int = 0
    refusal_attempts: int = 0
    generation_pending: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.name,
            "answerable_questions": self.answerable,
            "unanswerable_questions": self.unanswerable,
            "hit_rate_at_5": self.hits / self.answerable if self.answerable else None,
            "mrr": (
                sum(self.reciprocal_ranks) / self.answerable
                if self.answerable else None
            ),
            "citation_accuracy": (
                self.supported_sentences / self.factual_sentences
                if self.factual_sentences else None
            ),
            "correct_refusal_rate": (
                self.correct_refusals / self.refusal_attempts
                if self.refusal_attempts else None
            ),
            "mean_response_ms": (
                sum(self.answer_ms) / len(self.answer_ms) if self.answer_ms else None
            ),
            "mean_search_ms": (
                sum(self.search_ms) / len(self.search_ms) if self.search_ms else None
            ),
            "search_questions_measured": len(self.search_ms),
            "answer_requests_measured": len(self.answer_ms),
            "citation_sentences_measured": self.factual_sentences,
            "refusal_requests_measured": self.refusal_attempts,
            "generation_pending": self.generation_pending,
        }


def load_questions(path: Path = CASES_PATH) -> list[Question]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    questions = [
        Question(
            id=item["id"],
            document=item["document"],
            question=item["question"],
            answer=item["answer"],
            evidence_terms=tuple(item["evidence_terms"]),
        )
        for item in raw
    ]
    if len(questions) != 30:
        raise ValueError(f"Expected 30 evaluation questions, found {len(questions)}.")
    if len({question.id for question in questions}) != len(questions):
        raise ValueError("Evaluation question IDs must be unique.")
    if any(question.document not in SOURCES for question in questions):
        raise ValueError("An evaluation question refers to an unknown source document.")
    if any(question.answer is None and question.evidence_terms for question in questions):
        raise ValueError("Unanswerable questions must have no evidence terms.")
    if not any(question.answer is None for question in questions):
        raise ValueError("The evaluation set must include unanswerable questions.")
    return questions


def tokenize(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def is_relevant(text: str, evidence_terms: tuple[str, ...]) -> bool:
    required = {
        token
        for term in evidence_terms
        for token in tokenize(term)
    }
    return bool(required) and required <= tokenize(text)


def rank_of_first_hit(sources: list[dict[str, Any]], evidence_terms: tuple[str, ...]) -> int | None:
    for rank, source in enumerate(sources, 1):
        if is_relevant(str(source.get("text", "")), evidence_terms):
            return rank
    return None


def citation_sentence_counts(
    answer: str, sources: list[dict[str, Any]]
) -> tuple[int, int]:
    supported = 0
    factual = 0
    source_map = {
        int(source["citation"]): str(source.get("text", ""))
        for source in sources
        if "citation" in source
    }
    for sentence in (part.strip() for part in SENTENCE_RE.split(answer) if part.strip()):
        if sentence == REFUSAL:
            continue
        factual += 1
        citation_numbers = [int(number) for number in CITATION_RE.findall(sentence)]
        claim_terms = set(TOKEN_RE.findall(CITATION_RE.sub("", sentence).lower())) - STOP_WORDS
        valid = bool(citation_numbers)
        for citation_number in citation_numbers:
            source_text = source_map.get(citation_number)
            if source_text is None:
                valid = False
                continue
            source_terms = set(TOKEN_RE.findall(source_text.lower())) - STOP_WORDS
            if claim_terms and len(claim_terms & source_terms) / len(claim_terms) < 0.2:
                valid = False
        supported += int(valid)
    return supported, factual


def _clean_document_text(page_html: str) -> str:
    parser = PublicPageText()
    parser.feed(page_html)
    text = html.unescape(parser.text())
    if len(text) > MAX_DOCUMENT_CHARS:
        limit = text.rfind("\n", 0, MAX_DOCUMENT_CHARS)
        if limit < MAX_DOCUMENT_CHARS // 2:
            limit = text.rfind(" ", 0, MAX_DOCUMENT_CHARS)
        text = text[:limit if limit > 0 else MAX_DOCUMENT_CHARS].rstrip()
    if len(text) < 300:
        raise ValueError("Downloaded page did not contain enough readable document text.")
    return text + "\n"


def download_documents(destination: Path = DATA_DIR, timeout: float = 30.0) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    headers = {"User-Agent": "DocQuery evaluation harness (local public-source benchmark)"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for filename, url in SOURCES.items():
            target = destination / filename
            if target.is_file() and target.stat().st_size > 0:
                downloaded.append(target)
                continue
            response = client.get(url)
            response.raise_for_status()
            content = _clean_document_text(response.text)
            target.write_text(content, encoding="utf-8")
            downloaded.append(target)
    return downloaded


def _gateway_key_configured() -> bool:
    environment_key = os.environ.get("GATEWAY_KEY", "").strip()
    file_values = dotenv_values(ROOT / ".env")
    return bool(environment_key or str(file_values.get("GATEWAY_KEY") or "").strip())


def _ask_payload(question: Question, mode: str, rerank: bool) -> dict[str, Any]:
    return {"question": question.question, "search_mode": mode, "rerank": rerank}


def run_evaluation(
    base_url: str = "http://127.0.0.1:8001",
    delay_seconds: float = 12.0,
    download_missing: bool = True,
    max_answer_requests: int = 90,
) -> tuple[list[dict[str, Any]], str | None]:
    questions = load_questions()
    documents = (
        download_documents() if download_missing else
        [DATA_DIR / filename for filename in SOURCES]
    )
    missing = [path.name for path in documents if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing evaluation documents: {', '.join(missing)}")

    answerable_count = sum(question.answer is not None for question in questions)
    unanswerable_count = len(questions) - answerable_count
    metrics = [
        StrategyMetrics(name, answerable_count, unanswerable_count)
        for name, _, _ in STRATEGIES
    ]
    gateway_ready = _gateway_key_configured()
    generation_pending = (
        None if gateway_ready
        else "GATEWAY_KEY is not configured in the evaluator environment or .env."
    )
    answer_requests = 0
    last_answer_request_at: float | None = None

    with httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=httpx.Timeout(90.0, connect=5.0),
    ) as client:
        health = client.get("/health")
        health.raise_for_status()
        for document in documents:
            with document.open("rb") as stream:
                response = client.post(
                    "/ingest",
                    files={"file": (document.name, stream, "text/plain")},
                )
            response.raise_for_status()

        for strategy_index, (strategy_name, mode, rerank) in enumerate(STRATEGIES):
            strategy = metrics[strategy_index]
            print(f"Measuring retrieval: {strategy_name}", flush=True)
            for question in questions:
                search_started = time.monotonic()
                search_response = client.post(
                    "/search",
                    json=_ask_payload(question, mode, rerank),
                )
                strategy.search_ms.append((time.monotonic() - search_started) * 1000)
                search_response.raise_for_status()
                sources = search_response.json()["sources"]
                if question.answer is not None:
                    hit_rank = rank_of_first_hit(sources, question.evidence_terms)
                    strategy.reciprocal_ranks.append(
                        1.0 / hit_rank if hit_rank is not None else 0.0
                    )
                    strategy.hits += int(hit_rank is not None)

                if generation_pending:
                    continue
                if answer_requests >= max_answer_requests:
                    generation_pending = (
                        f"Stopped at configured limit of {max_answer_requests} answer requests."
                    )
                    strategy.generation_pending = generation_pending
                    continue
                if last_answer_request_at is not None:
                    remaining = delay_seconds - (time.monotonic() - last_answer_request_at)
                    if remaining > 0:
                        time.sleep(remaining)
                started = time.monotonic()
                answer_response = client.post(
                    "/ask",
                    json=_ask_payload(question, mode, rerank),
                )
                last_answer_request_at = time.monotonic()
                answer_requests += 1
                strategy.answer_ms.append((last_answer_request_at - started) * 1000)
                if answer_response.status_code in {401, 402, 429}:
                    detail = answer_response.json().get("detail", "Gateway limit reached.")
                    generation_pending = f"Gateway stopped evaluation: HTTP {answer_response.status_code}: {detail}"
                    strategy.generation_pending = generation_pending
                    break
                if answer_response.status_code in {502, 503, 504}:
                    detail = answer_response.json().get("detail", "Gateway unavailable.")
                    generation_pending = f"Gateway unavailable: {detail}"
                    strategy.generation_pending = generation_pending
                    break
                answer_response.raise_for_status()
                answer_data = answer_response.json()
                answer = str(answer_data.get("answer", ""))
                if question.answer is None:
                    strategy.refusal_attempts += 1
                    strategy.correct_refusals += int(answer.strip() == REFUSAL)
                elif answer.strip() != REFUSAL:
                    supported, factual = citation_sentence_counts(
                        answer, answer_data.get("sources", [])
                    )
                    strategy.supported_sentences += supported
                    strategy.factual_sentences += factual
            if generation_pending:
                strategy.generation_pending = generation_pending

    rows = [strategy.as_dict() for strategy in metrics]
    if generation_pending:
        for row in rows:
            row["generation_pending"] = generation_pending
    RESULTS_PATH.write_text(
        json.dumps(
            {
                "source_documents": [
                    {"filename": name, "url": url} for name, url in SOURCES.items()
                ],
                "question_count": len(questions),
                "answerable_count": answerable_count,
                "unanswerable_count": unanswerable_count,
                "answer_request_delay_seconds": delay_seconds,
                "answer_requests_made": answer_requests,
                "results": rows,
                "generation_pending": generation_pending,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return rows, generation_pending


def format_markdown_table(
    rows: list[dict[str, Any]], generation_pending: str | None
) -> str:
    headers = [
        "Strategy",
        "Hit rate@5",
        "MRR",
        "Citation accuracy",
        "Correct refusals",
        "Mean response (ms)",
        "Mean search (ms)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        if generation_pending:
            citation = "Pending"
            refusals = "Pending"
            response_time = "Pending"
        else:
            citation_value = row["citation_accuracy"]
            refusal_value = row["correct_refusal_rate"]
            response_value = row["mean_response_ms"]
            citation = "N/A" if citation_value is None else f"{citation_value:.3f}"
            refusals = "N/A" if refusal_value is None else f"{refusal_value:.3f}"
            response_time = "N/A" if response_value is None else f"{response_value:.1f}"
        search_value = row["mean_search_ms"]
        search_time = "N/A" if search_value is None else f"{search_value:.1f}"
        hit = row["hit_rate_at_5"]
        mrr = row["mrr"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["strategy"]),
                    "N/A" if hit is None else f"{hit:.3f}",
                    "N/A" if mrr is None else f"{mrr:.3f}",
                    citation,
                    refusals,
                    response_time,
                    search_time,
                ]
            )
            + " |"
        )
    note = (
        f"\n\nRetrieval metrics use {rows[0]['answerable_questions']} answerable "
        "questions; unanswerables are excluded from hit rate and MRR."
    )
    if generation_pending:
        note += f" Gateway-dependent measurements are pending: {generation_pending}"
    else:
        note += "\n\nAll displayed values were measured by the most recent benchmark run."
    return "\n".join(lines) + note


def update_readme_results(table: str) -> bool:
    if not README_PATH.is_file():
        return False
    content = README_PATH.read_text(encoding="utf-8")
    start = content.find(TABLE_START)
    end = content.find(TABLE_END)
    if start < 0 or end < start:
        return False
    content = (
        content[:start + len(TABLE_START)]
        + "\n\n"
        + table
        + "\n\n"
        + content[end:]
    )
    README_PATH.write_text(content, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark DocQuery retrieval, citations, refusals, and response time."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=12.0,
        help="Minimum delay between gateway-backed answers (default: 12 seconds).",
    )
    parser.add_argument("--max-answer-requests", type=int, default=90)
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use existing files in data/eval_public without downloading.",
    )
    args = parser.parse_args()
    if args.delay_seconds < 0 or args.max_answer_requests < 0:
        parser.error("delay and request limit must be non-negative.")
    try:
        rows, pending = run_evaluation(
            base_url=args.base_url,
            delay_seconds=args.delay_seconds,
            download_missing=not args.skip_download,
            max_answer_requests=args.max_answer_requests,
        )
    except (httpx.HTTPError, OSError, ValueError) as exc:
        pending = str(exc)
        print(f"Evaluation pending: {pending}", file=sys.stderr)
        return 2
    table = format_markdown_table(rows, pending)
    print(table)
    if not update_readme_results(table):
        print("README results not updated; README or results markers are absent.", file=sys.stderr)
    return 0 if not pending else 2


if __name__ == "__main__":
    raise SystemExit(main())
