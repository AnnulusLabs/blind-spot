from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", message="urllib3 .* doesn't match a supported version!")

import requests


DEFAULT_MODEL = "hermes3"
DEFAULT_TIMEOUT = 300


@dataclass
class BlindSpotReport:
    title: str
    assumptions: list[str]
    edge_cases: list[str]
    failure_modes: list[str]
    audiences: list[str]
    engine: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def has_findings(self) -> bool:
        return any((self.assumptions, self.edge_cases, self.failure_modes, self.audiences))


def load_document(path: str) -> tuple[str, str]:
    target = Path(path)
    return target.name, target.read_text(encoding="utf-8")


def build_prompt(title: str, document_text: str) -> str:
    return "\n".join(
        [
            "You are blind-spot, a harsh but useful reviewer.",
            f"Document title: {title}",
            "Return strict JSON with keys assumptions, edge_cases, failure_modes, audiences.",
            "Each value must be an array of short bullets tied to the document.",
            "Prefer concrete omissions over generic critique.",
            "",
            document_text[:12000],
        ]
    )


def parse_report(title: str, raw_text: str, engine: str) -> BlindSpotReport:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        payload = parse_markdownish(raw_text)
    return BlindSpotReport(
        title=title,
        assumptions=list(payload.get("assumptions", [])),
        edge_cases=list(payload.get("edge_cases", [])),
        failure_modes=list(payload.get("failure_modes", [])),
        audiences=list(payload.get("audiences", [])),
        engine=engine,
    )


def parse_markdownish(raw_text: str) -> dict[str, list[str]]:
    buckets = {
        "assumptions": [],
        "edge_cases": [],
        "failure_modes": [],
        "audiences": [],
    }
    current = None
    for line in raw_text.splitlines():
        stripped = line.strip()
        lowered = stripped.lower().strip(":")
        if lowered in buckets:
            current = lowered
            continue
        if current and stripped.startswith(("-", "*")):
            buckets[current].append(stripped[1:].strip())
    return buckets


def merge_reports(primary: BlindSpotReport, fallback: BlindSpotReport) -> BlindSpotReport:
    engine = primary.engine if primary.engine == fallback.engine else f"{primary.engine}+{fallback.engine}"
    return BlindSpotReport(
        title=primary.title,
        assumptions=primary.assumptions or fallback.assumptions,
        edge_cases=primary.edge_cases or fallback.edge_cases,
        failure_modes=primary.failure_modes or fallback.failure_modes,
        audiences=primary.audiences or fallback.audiences,
        engine=engine,
    )


class OllamaBlindSpotAnalyzer:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = "http://127.0.0.1:11434",
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def analyze_text(self, title: str, document_text: str) -> BlindSpotReport:
        response = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": build_prompt(title, document_text),
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.2},
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return parse_report(title, payload.get("response", "{}"), f"ollama:{self.model}")


class HeuristicBlindSpotAnalyzer:
    def analyze_text(self, title: str, document_text: str) -> BlindSpotReport:
        text = document_text.lower()
        assumptions: list[str] = []
        edge_cases: list[str] = []
        failure_modes: list[str] = []
        audiences: list[str] = []

        if not any(word in text for word in ("budget", "latency", "power", "cost")):
            assumptions.append("Resource limits are implied rather than specified.")
        if any(word in text for word in ("must", "always", "never", "obvious")):
            assumptions.append("The document relies on strong universal language that may hide exceptions.")
        if not any(word in text for word in ("operator", "maintainer", "owner")):
            assumptions.append("Operational ownership is not named explicitly.")

        if not any(word in text for word in ("offline", "disconnect", "network", "latency spike")):
            edge_cases.append("Network loss or degraded connectivity is not addressed.")
        if not any(word in text for word in ("permission", "access", "auth", "token")):
            edge_cases.append("Permission failures and partial authorization are missing.")
        if not any(word in text for word in ("retry", "resume", "checkpoint", "rollback")):
            edge_cases.append("Interrupted execution and resumption behavior are not defined.")

        if not any(word in text for word in ("error", "failure", "fallback", "degraded")):
            failure_modes.append("The document does not explain how failure is detected or surfaced.")
        if "model" in text and not any(word in text for word in ("timeout", "hallucination", "stale")):
            failure_modes.append("Model drift, stale outputs, or low-confidence generations are not handled.")
        if not any(word in text for word in ("audit", "log", "trace")):
            failure_modes.append("Auditability under incident conditions is under-specified.")

        if not any(word in text for word in ("new user", "beginner", "onboard")):
            audiences.append("New operators and low-context collaborators are not represented.")
        if not any(word in text for word in ("mobile", "phone", "remote")):
            audiences.append("Remote or mobile operators are not considered explicitly.")
        if not any(word in text for word in ("auditor", "reviewer", "compliance")):
            audiences.append("Auditors or external reviewers are missing from the audience model.")

        return BlindSpotReport(
            title=title,
            assumptions=assumptions or ["The document assumes shared background context."],
            edge_cases=edge_cases or ["Boundary-case behavior is not spelled out."],
            failure_modes=failure_modes or ["Failure recovery is under-described."],
            audiences=audiences or ["A less technical stakeholder perspective is absent."],
            engine="heuristic",
        )


def analyze_document(
    path: str,
    model: str = DEFAULT_MODEL,
    host: str = "http://127.0.0.1:11434",
    use_heuristic: bool = False,
    timeout: int = DEFAULT_TIMEOUT,
) -> BlindSpotReport:
    title, document_text = load_document(path)
    heuristic_report = HeuristicBlindSpotAnalyzer().analyze_text(title, document_text)
    if use_heuristic:
        return heuristic_report
    try:
        report = OllamaBlindSpotAnalyzer(model=model, host=host, timeout=timeout).analyze_text(title, document_text)
        if not report.has_findings():
            return heuristic_report
        return merge_reports(report, heuristic_report)
    except requests.RequestException:
        return heuristic_report
