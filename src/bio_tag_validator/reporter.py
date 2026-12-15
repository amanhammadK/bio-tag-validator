"""Human-readable text and JSON formatters for validation, stats, and evaluation reports."""

from __future__ import annotations

import json

from bio_tag_validator.models import DistributionStats, EvaluationReport, ValidationReport


def format_stats_text(stats: DistributionStats) -> str:
    """Format corpus distribution statistics as an aligned text summary."""
    lines = [
        f"Records:            {stats.record_count}",
        f"Tokens:             {stats.token_count}",
        f"Entities:           {stats.entity_count}",
        f"O-tag ratio:        {stats.o_ratio * 100:.2f}% "
        f"({stats.o_token_count}/{stats.token_count})",
        f"Mean entity length: {stats.mean_entity_length:.2f} {stats.length_unit}",
    ]
    if stats.imbalance_ratio is not None:
        lines.append(
            f"Imbalance ratio:    {stats.imbalance_ratio:.2f}x "
            f"(max={stats.most_frequent_label}, min={stats.least_frequent_label})"
        )
    else:
        lines.append("Imbalance ratio:    n/a")

    if stats.entity_counts:
        lines.append("")
        label_width = max(len("Label"), *(len(label) for label in stats.entity_counts))
        lines.append(f"{'Label':<{label_width}}  {'Count':>8}  {'Share':>7}")
        lines.append(f"{'-' * label_width}  {'-' * 8}  {'-' * 7}")
        for label, count in stats.entity_counts.items():
            share = (count / stats.entity_count * 100.0) if stats.entity_count > 0 else 0.0
            lines.append(f"{label:<{label_width}}  {count:>8}  {share:>6.2f}%")

    if stats.rare_labels:
        lines.append("")
        lines.append(f"Rare labels: {', '.join(stats.rare_labels)}")

    return "\n".join(lines)


def format_validation_text(report: ValidationReport, max_diagnostics: int = 50) -> str:
    """Format a ValidationReport as plain human-readable text."""
    status = "VALID" if report.valid else "INVALID"
    lines = [
        f"Status:   {status} ({report.error_count} error(s), {report.warning_count} warning(s))",
        f"Format:   {report.source_format} (scheme: {report.scheme})",
        f"Summary:  {report.stats.record_count} record(s), "
        f"{report.stats.token_count} token(s), {report.stats.entity_count} entity(ies)",
    ]

    if report.diagnostics:
        lines.append("")
        shown = report.diagnostics[:max_diagnostics] if max_diagnostics > 0 else report.diagnostics
        for diag in shown:
            tag = diag.severity.upper()
            loc_parts: list[str] = []
            if diag.line_number is not None:
                loc_parts.append(f"L{diag.line_number}")
            if diag.sentence_index is not None:
                loc_parts.append(f"sent={diag.sentence_index}")
            if diag.token_index is not None:
                loc_parts.append(f"tok={diag.token_index}")
            if diag.span_index is not None:
                loc_parts.append(f"span={diag.span_index}")
            loc = f" [{' '.join(loc_parts)}]" if loc_parts else ""
            lines.append(f"{tag:<7} {diag.code}{loc}: {diag.message}")

        omitted = len(report.diagnostics) - len(shown)
        if omitted > 0:
            lines.append(f"... and {omitted} more diagnostic(s) omitted (increase --max-errors)")

    return "\n".join(lines)


def format_evaluation_text(report: EvaluationReport) -> str:
    """Format an EvaluationReport as a CoNLL/seqeval-style classification table."""
    mode_str = "strict" if report.strict else "default (conlleval)"
    header_lines = [
        f"Format: {report.source_format} | Scheme: {report.scheme} | Mode: {mode_str}",
        f"Records: {report.record_count} | Gold entities: {report.gold_entities} | "
        f"Pred entities: {report.pred_entities}",
        "",
    ]

    labels = list(report.per_label.keys())
    name_width = max(len("weighted avg"), *(len(lbl) for lbl in labels)) if labels else 12
    col_header = (
        f"{'':<{name_width}}  {'precision':>9}  {'recall':>9}  {'f1-score':>9}  {'support':>8}"
    )
    sep = "-" * len(col_header)
    rows = [col_header, sep]

    for label in labels:
        m = report.per_label[label]
        rows.append(
            f"{label:<{name_width}}  {m.precision:>9.4f}  {m.recall:>9.4f}  "
            f"{m.f1:>9.4f}  {m.support:>8}"
        )

    rows.append(sep)
    rows.append(
        f"{'micro avg':<{name_width}}  {report.micro.precision:>9.4f}  "
        f"{report.micro.recall:>9.4f}  {report.micro.f1:>9.4f}  {report.gold_entities:>8}"
    )
    rows.append(
        f"{'macro avg':<{name_width}}  {report.macro_precision:>9.4f}  "
        f"{report.macro_recall:>9.4f}  {report.macro_f1:>9.4f}  {report.gold_entities:>8}"
    )
    rows.append(
        f"{'weighted avg':<{name_width}}  {report.weighted_precision:>9.4f}  "
        f"{report.weighted_recall:>9.4f}  {report.weighted_f1:>9.4f}  {report.gold_entities:>8}"
    )

    return "\n".join(header_lines + rows)


def format_json(payload: dict[str, object]) -> str:
    """Serialize a report dictionary to pretty-printed JSON."""
    return json.dumps(payload, indent=2, ensure_ascii=False)
