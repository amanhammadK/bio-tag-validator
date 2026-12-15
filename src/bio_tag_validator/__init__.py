"""NER sequence-labeling corpus validator, converter, and seqeval-compatible evaluator."""

from bio_tag_validator.converter import (
    bio_to_bioes,
    bioes_to_bio,
    conll_to_spans,
    convert_conll_scheme,
    encode_entities,
    extract_entities,
    spans_to_conll,
    tokenize_with_offsets,
)
from bio_tag_validator.evaluator import evaluate_sequences, evaluate_spans
from bio_tag_validator.models import (
    CharSpan,
    Diagnostic,
    DistributionStats,
    EvaluationReport,
    LabelMetrics,
    Sentence,
    SpanDocument,
    Token,
    TokenEntity,
    ValidationReport,
)
from bio_tag_validator.parsers import (
    detect_format,
    detect_scheme,
    format_conll,
    format_span_jsonl,
    parse_conll,
    parse_span_jsonl,
    read_conll_file,
    read_span_jsonl_file,
    split_tag,
)
from bio_tag_validator.validator import (
    compute_conll_stats,
    compute_span_stats,
    validate_conll,
    validate_spans,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CharSpan",
    "Diagnostic",
    "DistributionStats",
    "EvaluationReport",
    "LabelMetrics",
    "Sentence",
    "SpanDocument",
    "Token",
    "TokenEntity",
    "ValidationReport",
    "bio_to_bioes",
    "bioes_to_bio",
    "compute_conll_stats",
    "compute_span_stats",
    "conll_to_spans",
    "convert_conll_scheme",
    "detect_format",
    "detect_scheme",
    "encode_entities",
    "evaluate_sequences",
    "evaluate_spans",
    "extract_entities",
    "format_conll",
    "format_span_jsonl",
    "parse_conll",
    "parse_span_jsonl",
    "read_conll_file",
    "read_span_jsonl_file",
    "spans_to_conll",
    "split_tag",
    "tokenize_with_offsets",
    "validate_conll",
    "validate_spans",
]
