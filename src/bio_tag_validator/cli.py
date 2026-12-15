"""Command-line interface for bio-tag-validator."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from bio_tag_validator import __version__
from bio_tag_validator.converter import (
    conll_to_spans,
    convert_conll_scheme,
    spans_to_conll,
)
from bio_tag_validator.evaluator import evaluate_sequences, evaluate_spans
from bio_tag_validator.parsers import (
    detect_format,
    format_conll,
    format_span_jsonl,
    parse_conll,
    parse_span_jsonl,
)
from bio_tag_validator.reporter import (
    format_evaluation_text,
    format_json,
    format_stats_text,
    format_validation_text,
)
from bio_tag_validator.validator import (
    compute_conll_stats,
    compute_span_stats,
    validate_conll,
    validate_spans,
)


def _normalize_delimiter(raw: str | None) -> str | None:
    if raw is None:
        return None
    if raw == r"\t":
        return "\t"
    return raw


def _read_text(path_arg: str) -> tuple[str, Path | None]:
    if path_arg == "-":
        return sys.stdin.read(), None
    path = Path(path_arg)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    return path.read_text(encoding="utf-8"), path


def _parse_allow_labels(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    labels = [item.strip() for item in raw.split(",") if item.strip()]
    return labels if labels else None


def _cmd_validate(args: argparse.Namespace) -> int:
    text, path = _read_text(args.input)
    fmt = detect_format(path=path, content=text) if args.format == "auto" else args.format
    delimiter = _normalize_delimiter(args.delimiter)
    allow_labels = _parse_allow_labels(args.allow_labels)

    if fmt == "conll":
        sentences, parse_diags = parse_conll(
            text,
            token_col=args.token_col,
            tag_col=args.tag_col,
            delimiter=delimiter,
        )
        report = validate_conll(
            sentences,
            scheme=args.scheme,
            parse_diagnostics=parse_diags,
            imbalance_threshold=args.imbalance_threshold,
            min_label_count=args.min_label_count,
            allow_labels=allow_labels,
        )
    else:
        docs, parse_diags = parse_span_jsonl(text)
        report = validate_spans(
            docs,
            parse_diagnostics=parse_diags,
            imbalance_threshold=args.imbalance_threshold,
            min_label_count=args.min_label_count,
            allow_labels=allow_labels,
            tokenizer=args.tokenizer,
            check_token_alignment=not args.no_token_alignment,
        )

    if args.json:
        print(format_json(report.to_dict()))
    else:
        print(format_validation_text(report, max_diagnostics=args.max_errors))

    if report.error_count > 0:
        return 1
    if args.strict_warnings and report.warning_count > 0:
        return 1
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    text, path = _read_text(args.input)
    source_fmt = (
        detect_format(path=path, content=text)
        if args.source_format == "auto"
        else args.source_format
    )
    delimiter = _normalize_delimiter(args.delimiter)
    out_delimiter = delimiter if delimiter is not None else " "
    target = args.target_format

    conversion_errors = 0

    if source_fmt == "conll":
        sentences, parse_diags = parse_conll(
            text,
            token_col=args.token_col,
            tag_col=args.tag_col,
            delimiter=delimiter,
        )
        if parse_diags:
            for diag in parse_diags:
                print(f"{diag.severity.upper()} {diag.code}: {diag.message}", file=sys.stderr)
            if args.strict:
                return 1

        if target in {"bio", "bioes"}:
            converted = convert_conll_scheme(
                sentences,
                target_scheme=target,
                source_scheme=args.source_scheme,
                strict=args.strict,
            )
            rendered = format_conll(converted, delimiter=out_delimiter)
        else:
            docs = conll_to_spans(
                sentences,
                scheme=args.source_scheme,
                strict=args.strict,
            )
            rendered = format_span_jsonl(docs)
    else:
        docs, parse_diags = parse_span_jsonl(text)
        if parse_diags:
            for diag in parse_diags:
                print(f"{diag.severity.upper()} {diag.code}: {diag.message}", file=sys.stderr)
            if args.strict:
                return 1

        if target == "jsonl":
            rendered = format_span_jsonl(docs)
        else:
            sentences, conv_diags = spans_to_conll(
                docs,
                target_scheme=target,
                tokenizer=args.tokenizer,
                alignment=args.alignment,
            )
            for diag in conv_diags:
                if diag.severity == "error":
                    conversion_errors += 1
                print(f"{diag.severity.upper()} {diag.code}: {diag.message}", file=sys.stderr)
            rendered = format_conll(sentences, delimiter=out_delimiter)

    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    if args.strict and conversion_errors > 0:
        return 1
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    gold_text, gold_path = _read_text(args.gold)
    pred_text, _ = _read_text(args.pred)
    fmt = detect_format(path=gold_path, content=gold_text) if args.format == "auto" else args.format
    delimiter = _normalize_delimiter(args.delimiter)

    if fmt == "conll":
        gold_sents, gold_diags = parse_conll(
            gold_text,
            token_col=args.token_col,
            tag_col=args.tag_col,
            delimiter=delimiter,
        )
        pred_sents, pred_diags = parse_conll(
            pred_text,
            token_col=args.token_col,
            tag_col=args.tag_col,
            delimiter=delimiter,
        )
        for diag in (*gold_diags, *pred_diags):
            print(f"{diag.severity.upper()} {diag.code}: {diag.message}", file=sys.stderr)
        report = evaluate_sequences(
            gold_sents,
            pred_sents,
            scheme=args.scheme,
            strict=args.strict,
        )
    else:
        gold_docs, gold_diags = parse_span_jsonl(gold_text)
        pred_docs, pred_diags = parse_span_jsonl(pred_text)
        for diag in (*gold_diags, *pred_diags):
            print(f"{diag.severity.upper()} {diag.code}: {diag.message}", file=sys.stderr)
        report = evaluate_spans(gold_docs, pred_docs)

    if args.json:
        print(format_json(report.to_dict()))
    else:
        print(format_evaluation_text(report))

    if args.min_f1 is not None and report.micro.f1 < args.min_f1:
        print(
            f"Micro F1 {report.micro.f1:.4f} is below required threshold {args.min_f1:.4f}",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    text, path = _read_text(args.input)
    fmt = detect_format(path=path, content=text) if args.format == "auto" else args.format
    delimiter = _normalize_delimiter(args.delimiter)

    if fmt == "conll":
        sentences, parse_diags = parse_conll(
            text,
            token_col=args.token_col,
            tag_col=args.tag_col,
            delimiter=delimiter,
        )
        for diag in parse_diags:
            print(f"{diag.severity.upper()} {diag.code}: {diag.message}", file=sys.stderr)
        stats = compute_conll_stats(
            sentences,
            scheme=args.scheme,
            min_label_count=args.min_label_count,
        )
    else:
        docs, parse_diags = parse_span_jsonl(text)
        for diag in parse_diags:
            print(f"{diag.severity.upper()} {diag.code}: {diag.message}", file=sys.stderr)
        stats = compute_span_stats(
            docs,
            tokenizer=args.tokenizer,
            min_label_count=args.min_label_count,
        )

    if args.json:
        print(format_json(stats.to_dict()))
    else:
        print(format_stats_text(stats))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="bio-tag-validator",
        description=(
            "Validate, convert, and evaluate NER corpora across CoNLL BIO/BIOES "
            "and character-offset span JSONL."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate
    p_val = subparsers.add_parser(
        "validate",
        help="Validate a CoNLL BIO/BIOES or character-span JSONL dataset",
    )
    p_val.add_argument("input", help="Path to dataset file (or '-' for stdin)")
    p_val.add_argument(
        "--format",
        choices=["auto", "conll", "jsonl"],
        default="auto",
        help="Input format (default: auto)",
    )
    p_val.add_argument(
        "--scheme",
        choices=["auto", "bio", "bioes"],
        default="auto",
        help="Tagging scheme for CoNLL inputs (default: auto)",
    )
    p_val.add_argument("--token-col", type=int, default=0, help="Token column index (default: 0)")
    p_val.add_argument("--tag-col", type=int, default=-1, help="Tag column index (default: -1)")
    p_val.add_argument("--delimiter", default=None, help="Column delimiter (default: whitespace)")
    p_val.add_argument(
        "--tokenizer",
        choices=["wordpunct", "whitespace"],
        default="wordpunct",
        help="Tokenizer for JSONL alignment checks (default: wordpunct)",
    )
    p_val.add_argument(
        "--no-token-alignment",
        action="store_true",
        help="Disable tokenizer boundary alignment checks on JSONL spans",
    )
    p_val.add_argument(
        "--imbalance-threshold",
        type=float,
        default=10.0,
        help="Warn when max/min entity count ratio exceeds this value (default: 10.0)",
    )
    p_val.add_argument(
        "--min-label-count",
        type=int,
        default=5,
        help="Warn for entity labels with fewer occurrences than this (default: 5)",
    )
    p_val.add_argument(
        "--allow-labels",
        default=None,
        help="Comma-separated allowlist of valid entity labels (e.g. PER,ORG,LOC,MISC)",
    )
    p_val.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Return exit code 1 if warnings are reported",
    )
    p_val.add_argument(
        "--max-errors",
        type=int,
        default=50,
        help="Maximum diagnostics to print in text mode (0 for unlimited, default: 50)",
    )
    p_val.add_argument("--json", action="store_true", help="Emit validation report as JSON")
    p_val.set_defaults(func=_cmd_validate)

    # convert
    p_conv = subparsers.add_parser(
        "convert",
        help="Convert datasets between CoNLL BIO, CoNLL BIOES, and span JSONL",
    )
    p_conv.add_argument("input", help="Path to source dataset file (or '-' for stdin)")
    p_conv.add_argument("-o", "--output", default=None, help="Output file path (default: stdout)")
    p_conv.add_argument(
        "--from",
        dest="source_format",
        choices=["auto", "conll", "jsonl"],
        default="auto",
        help="Source format (default: auto)",
    )
    p_conv.add_argument(
        "--to",
        dest="target_format",
        choices=["bio", "bioes", "jsonl"],
        required=True,
        help="Target format/scheme",
    )
    p_conv.add_argument(
        "--source-scheme",
        choices=["auto", "bio", "bioes"],
        default="auto",
        help="Source CoNLL scheme (default: auto)",
    )
    p_conv.add_argument("--token-col", type=int, default=0, help="Token column index (default: 0)")
    p_conv.add_argument("--tag-col", type=int, default=-1, help="Tag column index (default: -1)")
    p_conv.add_argument("--delimiter", default=None, help="Column delimiter (default: whitespace)")
    p_conv.add_argument(
        "--tokenizer",
        choices=["wordpunct", "whitespace"],
        default="wordpunct",
        help="Tokenizer for JSONL -> CoNLL conversion (default: wordpunct)",
    )
    p_conv.add_argument(
        "--alignment",
        choices=["strict", "expand"],
        default="strict",
        help="How to handle misaligned spans when converting JSONL -> CoNLL (default: strict)",
    )
    p_conv.add_argument(
        "--strict",
        action="store_true",
        help="Fail with exit code 1 on illegal transitions or alignment errors",
    )
    p_conv.set_defaults(func=_cmd_convert)

    # evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        help="Compute exact entity-level Precision, Recall, and F1 (CoNLL seqeval semantics)",
    )
    p_eval.add_argument("gold", help="Path to gold-standard dataset file")
    p_eval.add_argument("pred", help="Path to predicted dataset file")
    p_eval.add_argument(
        "--format",
        choices=["auto", "conll", "jsonl"],
        default="auto",
        help="Dataset format (default: auto)",
    )
    p_eval.add_argument(
        "--scheme",
        choices=["auto", "bio", "bioes"],
        default="auto",
        help="CoNLL tagging scheme (default: auto)",
    )
    p_eval.add_argument(
        "--strict",
        action="store_true",
        help="Use strict BIO/BIOES chunk extraction (seqeval mode='strict')",
    )
    p_eval.add_argument("--token-col", type=int, default=0, help="Token column index (default: 0)")
    p_eval.add_argument("--tag-col", type=int, default=-1, help="Tag column index (default: -1)")
    p_eval.add_argument("--delimiter", default=None, help="Column delimiter (default: whitespace)")
    p_eval.add_argument(
        "--min-f1",
        type=float,
        default=None,
        help="Optional CI threshold: exit 1 if micro F1 is below this value",
    )
    p_eval.add_argument("--json", action="store_true", help="Emit evaluation metrics as JSON")
    p_eval.set_defaults(func=_cmd_evaluate)

    # stats
    p_stats = subparsers.add_parser(
        "stats",
        help="Print corpus label distribution, O-tag ratio, and imbalance metrics",
    )
    p_stats.add_argument("input", help="Path to dataset file (or '-' for stdin)")
    p_stats.add_argument(
        "--format",
        choices=["auto", "conll", "jsonl"],
        default="auto",
        help="Input format (default: auto)",
    )
    p_stats.add_argument(
        "--scheme",
        choices=["auto", "bio", "bioes"],
        default="auto",
        help="Tagging scheme for CoNLL inputs (default: auto)",
    )
    p_stats.add_argument("--token-col", type=int, default=0, help="Token column index (default: 0)")
    p_stats.add_argument("--tag-col", type=int, default=-1, help="Tag column index (default: -1)")
    p_stats.add_argument("--delimiter", default=None, help="Column delimiter (default: whitespace)")
    p_stats.add_argument(
        "--tokenizer",
        choices=["wordpunct", "whitespace"],
        default="wordpunct",
        help="Tokenizer for JSONL token statistics (default: wordpunct)",
    )
    p_stats.add_argument(
        "--min-label-count",
        type=int,
        default=5,
        help="Threshold below which labels are marked rare (default: 5)",
    )
    p_stats.add_argument("--json", action="store_true", help="Emit statistics as JSON")
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the bio-tag-validator CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
