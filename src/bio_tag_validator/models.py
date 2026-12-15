"""Core data models for NER corpus validation, conversion, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Token:
    """A single token and its NER tag from a CoNLL-formatted dataset."""

    text: str
    tag: str
    line_number: int = 0
    columns: tuple[str, ...] = ()


@dataclass
class Sentence:
    """A tokenized sentence with sequence labels."""

    index: int
    tokens: list[Token]
    doc_id: str | None = None
    start_line: int = 1

    @property
    def texts(self) -> list[str]:
        return [tok.text for tok in self.tokens]

    @property
    def tags(self) -> list[str]:
        return [tok.tag for tok in self.tokens]


@dataclass(frozen=True)
class TokenEntity:
    """An entity span expressed as half-open token indices [start, end)."""

    label: str
    start: int
    end: int
    tokens: tuple[str, ...] = ()

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class CharSpan:
    """An entity span expressed as half-open character offsets [start, end)."""

    start: int
    end: int
    label: str

    @property
    def length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "label": self.label}


@dataclass
class SpanDocument:
    """A text document annotated with character-offset entity spans."""

    index: int
    text: str
    spans: list[CharSpan]
    line_number: int = 1
    doc_id: str | None = None


@dataclass(frozen=True)
class Diagnostic:
    """A structured validation or conversion error/warning."""

    code: str
    severity: str
    message: str
    sentence_index: int | None = None
    token_index: int | None = None
    line_number: int | None = None
    span_index: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.line_number is not None:
            payload["line_number"] = self.line_number
        if self.sentence_index is not None:
            payload["sentence_index"] = self.sentence_index
        if self.token_index is not None:
            payload["token_index"] = self.token_index
        if self.span_index is not None:
            payload["span_index"] = self.span_index
        if self.details:
            payload["details"] = self.details
        return payload


@dataclass
class DistributionStats:
    """Corpus-level entity and tag distribution statistics."""

    record_count: int
    token_count: int
    entity_count: int
    o_token_count: int
    o_ratio: float
    entity_counts: dict[str, int]
    tag_counts: dict[str, int]
    mean_entity_length: float
    length_unit: str
    imbalance_ratio: float | None
    most_frequent_label: str | None
    least_frequent_label: str | None
    rare_labels: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_count": self.record_count,
            "token_count": self.token_count,
            "entity_count": self.entity_count,
            "o_token_count": self.o_token_count,
            "o_ratio": round(self.o_ratio, 6),
            "entity_counts": dict(self.entity_counts),
            "tag_counts": dict(self.tag_counts),
            "mean_entity_length": round(self.mean_entity_length, 4),
            "length_unit": self.length_unit,
            "imbalance_ratio": (
                round(self.imbalance_ratio, 4) if self.imbalance_ratio is not None else None
            ),
            "most_frequent_label": self.most_frequent_label,
            "least_frequent_label": self.least_frequent_label,
            "rare_labels": list(self.rare_labels),
        }


@dataclass
class ValidationReport:
    """Complete validation outcome for a CoNLL or span JSONL corpus."""

    source_format: str
    scheme: str
    valid: bool
    error_count: int
    warning_count: int
    diagnostics: list[Diagnostic]
    stats: DistributionStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "scheme": self.scheme,
            "valid": self.valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "diagnostics": [diag.to_dict() for diag in self.diagnostics],
            "stats": self.stats.to_dict(),
        }


@dataclass(frozen=True)
class LabelMetrics:
    """Exact entity-level precision, recall, and F1 for a single label or aggregate."""

    label: str
    tp: int
    fp: int
    fn: int
    support: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "support": self.support,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
        }


@dataclass
class EvaluationReport:
    """Exact entity-level evaluation metrics following CoNLL seqeval semantics."""

    source_format: str
    scheme: str
    strict: bool
    record_count: int
    gold_entities: int
    pred_entities: int
    micro: LabelMetrics
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    per_label: dict[str, LabelMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "scheme": self.scheme,
            "strict": self.strict,
            "record_count": self.record_count,
            "gold_entities": self.gold_entities,
            "pred_entities": self.pred_entities,
            "micro": self.micro.to_dict(),
            "macro": {
                "precision": round(self.macro_precision, 6),
                "recall": round(self.macro_recall, 6),
                "f1": round(self.macro_f1, 6),
            },
            "weighted": {
                "precision": round(self.weighted_precision, 6),
                "recall": round(self.weighted_recall, 6),
                "f1": round(self.weighted_f1, 6),
            },
            "per_label": {label: metrics.to_dict() for label, metrics in self.per_label.items()},
        }
