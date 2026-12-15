"""Parsers and serializers for CoNLL BIO/BIOES and character-offset span JSONL."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from bio_tag_validator.models import CharSpan, Diagnostic, Sentence, SpanDocument, Token

VALID_BIO_PREFIXES = frozenset({"B", "I", "O"})
VALID_BIOES_PREFIXES = frozenset({"B", "I", "O", "E", "S"})

_COMMENT_DIRECTIVE_RE = re.compile(
    r"^#\s*(?:sent_id|text|doc_id|newdoc|newpar|id|source|global\.columns)\b",
    re.IGNORECASE,
)
_DOC_ID_COMMENT_RE = re.compile(r"^#\s*(?:doc_id|newdoc\s+id)\s*=\s*(.+)$", re.IGNORECASE)
_NER_TAG_SHAPE_RE = re.compile(r"^(?:O|[BIOES]-[^\s]+)$")


def split_tag(tag: str) -> tuple[str, str | None]:
    """Split a BIO/BIOES tag into (prefix, entity_label).

    Examples:
        "O" -> ("O", None)
        "B-PER" -> ("B", "PER")
        "I-LOC-EXT" -> ("I", "LOC-EXT")
        "INVALID" -> ("INVALID", None)
    """
    if tag == "O":
        return ("O", None)
    if "-" in tag:
        prefix, label = tag.split("-", 1)
        return (prefix, label)
    return (tag, None)


def detect_scheme(sentences: Sequence[Sentence]) -> str:
    """Detect whether a CoNLL corpus uses 'bioes' or 'bio' tagging."""
    for sentence in sentences:
        for token in sentence.tokens:
            prefix, _ = split_tag(token.tag)
            if prefix in {"E", "S"}:
                return "bioes"
    return "bio"


def detect_format(path: str | Path | None = None, content: str | None = None) -> str:
    """Infer dataset format ('conll' or 'jsonl') from file extension or content."""
    if path is not None:
        suffix = Path(path).suffix.lower()
        if suffix in {".jsonl", ".ndjson"}:
            return "jsonl"
        if suffix in {".conll", ".conllu", ".bio", ".bioes", ".iob", ".iob2"}:
            return "conll"

    if content is not None:
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("{"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        return "jsonl"
                except json.JSONDecodeError:
                    pass
            return "conll"

    return "conll"


def _is_comment_line(stripped: str, parts: list[str], tag_col: int) -> bool:
    """Distinguish CoNLL metadata comment lines from literal '#' token rows."""
    if not stripped.startswith("#"):
        return False
    if _COMMENT_DIRECTIVE_RE.match(stripped):
        return True
    if len(parts) == 1:
        return True
    try:
        candidate_tag = parts[tag_col]
    except IndexError:
        return True
    return not bool(_NER_TAG_SHAPE_RE.match(candidate_tag))


def parse_conll(
    text: str,
    token_col: int = 0,
    tag_col: int = -1,
    delimiter: str | None = None,
    skip_docstart: bool = True,
    skip_comments: bool = True,
) -> tuple[list[Sentence], list[Diagnostic]]:
    """Parse CoNLL-style column text into Sentences plus any structural parse diagnostics."""
    sentences: list[Sentence] = []
    diagnostics: list[Diagnostic] = []

    current_tokens: list[Token] = []
    current_start_line: int | None = None
    current_doc_id: str | None = None
    doc_counter = 0

    def flush_sentence() -> None:
        nonlocal current_tokens, current_start_line
        if current_tokens:
            sentences.append(
                Sentence(
                    index=len(sentences),
                    tokens=current_tokens,
                    doc_id=current_doc_id,
                    start_line=current_start_line or current_tokens[0].line_number,
                )
            )
            current_tokens = []
            current_start_line = None

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            flush_sentence()
            continue

        parts = stripped.split() if delimiter is None else raw_line.rstrip("\r\n").split(delimiter)

        if skip_comments and _is_comment_line(stripped, parts, tag_col):
            doc_match = _DOC_ID_COMMENT_RE.match(stripped)
            if doc_match:
                flush_sentence()
                current_doc_id = doc_match.group(1).strip()
            continue

        if skip_docstart and parts and parts[0] == "-DOCSTART-":
            flush_sentence()
            doc_counter += 1
            current_doc_id = f"doc-{doc_counter}"
            continue

        if len(parts) < 2:
            diagnostics.append(
                Diagnostic(
                    code="MALFORMED_CONLL_LINE",
                    severity="error",
                    message=(
                        f"Line {line_number} has fewer than 2 columns "
                        f"(got {len(parts)}): {stripped!r}"
                    ),
                    sentence_index=len(sentences),
                    line_number=line_number,
                    details={"column_count": len(parts), "raw_line": stripped},
                )
            )
            continue

        try:
            token_text = parts[token_col]
            tag = parts[tag_col]
        except IndexError:
            diagnostics.append(
                Diagnostic(
                    code="COLUMN_OUT_OF_RANGE",
                    severity="error",
                    message=(
                        f"Line {line_number} has {len(parts)} columns; cannot access "
                        f"token_col={token_col} and tag_col={tag_col}"
                    ),
                    sentence_index=len(sentences),
                    line_number=line_number,
                    details={
                        "column_count": len(parts),
                        "token_col": token_col,
                        "tag_col": tag_col,
                    },
                )
            )
            continue

        if current_start_line is None:
            current_start_line = line_number
        current_tokens.append(
            Token(
                text=token_text,
                tag=tag,
                line_number=line_number,
                columns=tuple(parts),
            )
        )

    flush_sentence()
    return sentences, diagnostics


def read_conll_file(
    path: str | Path,
    token_col: int = 0,
    tag_col: int = -1,
    delimiter: str | None = None,
    skip_docstart: bool = True,
    skip_comments: bool = True,
    encoding: str = "utf-8",
) -> tuple[list[Sentence], list[Diagnostic]]:
    """Read and parse a CoNLL file from disk."""
    content = Path(path).read_text(encoding=encoding)
    return parse_conll(
        content,
        token_col=token_col,
        tag_col=tag_col,
        delimiter=delimiter,
        skip_docstart=skip_docstart,
        skip_comments=skip_comments,
    )


def format_conll(
    sentences: Sequence[Sentence],
    delimiter: str = " ",
    preserve_columns: bool = False,
    tag_col: int = -1,
) -> str:
    """Serialize Sentences into CoNLL format."""
    blocks: list[str] = []
    for sentence in sentences:
        lines: list[str] = []
        for token in sentence.tokens:
            if preserve_columns and len(token.columns) >= 2:
                cols = list(token.columns)
                try:
                    cols[tag_col] = token.tag
                except IndexError:
                    cols = [token.text, token.tag]
                lines.append(delimiter.join(cols))
            else:
                lines.append(f"{token.text}{delimiter}{token.tag}")
        blocks.append("\n".join(lines))
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_span_jsonl(
    text: str,
    text_key: str = "text",
    spans_key: str | None = None,
) -> tuple[list[SpanDocument], list[Diagnostic]]:
    """Parse character-offset span JSONL into SpanDocuments plus parse diagnostics.

    Supports span entries as dicts (`{"start": 0, "end": 4, "label": "PER"}`)
    or 3-element arrays (`[0, 4, "PER"]`). When `spans_key` is None, checks
    `"spans"`, `"entities"`, and `"labels"` in order.
    """
    documents: list[SpanDocument] = []
    diagnostics: list[Diagnostic] = []

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            diagnostics.append(
                Diagnostic(
                    code="INVALID_JSON",
                    severity="error",
                    message=f"Line {line_number} is not valid JSON: {exc.msg}",
                    line_number=line_number,
                    details={"error": exc.msg, "colno": exc.colno},
                )
            )
            continue

        if not isinstance(record, dict):
            diagnostics.append(
                Diagnostic(
                    code="INVALID_RECORD_TYPE",
                    severity="error",
                    message=(
                        f"Line {line_number} must be a JSON object, got {type(record).__name__}"
                    ),
                    line_number=line_number,
                )
            )
            continue

        if text_key not in record:
            diagnostics.append(
                Diagnostic(
                    code="MISSING_TEXT_FIELD",
                    severity="error",
                    message=f"Line {line_number} is missing required '{text_key}' field",
                    line_number=line_number,
                )
            )
            continue

        doc_text = record[text_key]
        if not isinstance(doc_text, str):
            diagnostics.append(
                Diagnostic(
                    code="INVALID_TEXT_TYPE",
                    severity="error",
                    message=(
                        f"Line {line_number} field '{text_key}' must be a string, "
                        f"got {type(doc_text).__name__}"
                    ),
                    line_number=line_number,
                )
            )
            continue

        resolved_spans_key = spans_key
        if resolved_spans_key is None:
            for candidate in ("spans", "entities", "labels"):
                if candidate in record:
                    resolved_spans_key = candidate
                    break

        if resolved_spans_key is None or resolved_spans_key not in record:
            expected = spans_key or "spans/entities/labels"
            diagnostics.append(
                Diagnostic(
                    code="MISSING_SPANS_FIELD",
                    severity="error",
                    message=f"Line {line_number} is missing span field ({expected})",
                    line_number=line_number,
                )
            )
            continue

        raw_spans = record[resolved_spans_key]
        if not isinstance(raw_spans, list):
            diagnostics.append(
                Diagnostic(
                    code="INVALID_SPANS_FIELD",
                    severity="error",
                    message=(
                        f"Line {line_number} field '{resolved_spans_key}' must be a list, "
                        f"got {type(raw_spans).__name__}"
                    ),
                    line_number=line_number,
                )
            )
            continue

        doc_index = len(documents)
        parsed_spans: list[CharSpan] = []

        for span_idx, entry in enumerate(raw_spans):
            start: object
            end: object
            label: object
            if isinstance(entry, dict):
                start = entry.get("start")
                end = entry.get("end")
                label = (
                    entry.get("label")
                    if "label" in entry
                    else entry.get("type", entry.get("entity", entry.get("tag")))
                )
            elif isinstance(entry, list) and len(entry) == 3:
                start, end, label = entry
            else:
                diagnostics.append(
                    Diagnostic(
                        code="MALFORMED_SPAN_ENTRY",
                        severity="error",
                        message=(
                            f"Line {line_number} span[{span_idx}] must be an object "
                            f"{{start, end, label}} or [start, end, label] triple"
                        ),
                        sentence_index=doc_index,
                        span_index=span_idx,
                        line_number=line_number,
                    )
                )
                continue

            if not _is_strict_int(start) or not _is_strict_int(end):
                diagnostics.append(
                    Diagnostic(
                        code="INVALID_SPAN_OFFSETS",
                        severity="error",
                        message=(
                            f"Line {line_number} span[{span_idx}] start/end must be integers "
                            f"(got start={start!r}, end={end!r})"
                        ),
                        sentence_index=doc_index,
                        span_index=span_idx,
                        line_number=line_number,
                    )
                )
                continue

            if not isinstance(label, str):
                diagnostics.append(
                    Diagnostic(
                        code="INVALID_SPAN_LABEL",
                        severity="error",
                        message=(
                            f"Line {line_number} span[{span_idx}] label must be a string "
                            f"(got {label!r})"
                        ),
                        sentence_index=doc_index,
                        span_index=span_idx,
                        line_number=line_number,
                    )
                )
                continue

            assert isinstance(start, int) and isinstance(end, int)
            parsed_spans.append(CharSpan(start=start, end=end, label=label))

        raw_id = record.get("id", record.get("doc_id"))
        doc_id = str(raw_id) if raw_id is not None else None
        documents.append(
            SpanDocument(
                index=doc_index,
                text=doc_text,
                spans=parsed_spans,
                line_number=line_number,
                doc_id=doc_id,
            )
        )

    return documents, diagnostics


def read_span_jsonl_file(
    path: str | Path,
    text_key: str = "text",
    spans_key: str | None = None,
    encoding: str = "utf-8",
) -> tuple[list[SpanDocument], list[Diagnostic]]:
    """Read and parse a character-offset span JSONL file from disk."""
    content = Path(path).read_text(encoding=encoding)
    return parse_span_jsonl(content, text_key=text_key, spans_key=spans_key)


def format_span_jsonl(documents: Sequence[SpanDocument], include_id: bool = True) -> str:
    """Serialize SpanDocuments to JSONL."""
    lines: list[str] = []
    for doc in documents:
        payload: dict[str, object] = {}
        if include_id and doc.doc_id is not None:
            payload["id"] = doc.doc_id
        payload["text"] = doc.text
        payload["spans"] = [span.to_dict() for span in doc.spans]
        lines.append(json.dumps(payload, ensure_ascii=False))
    return ("\n".join(lines) + "\n") if lines else ""
