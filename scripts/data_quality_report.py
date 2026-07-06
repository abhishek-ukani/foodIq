"""
Milestone 0 — Data Quality Report

Runs a set of checks against the builder-hub Postgres database and writes
a markdown report. This is an internal diagnostic, not a portfolio
deliverable (see AI_Project_Plan_FoodIQ.md, M0) -- keep the output report
out of the public repo.

Usage:
    python data_quality_report.py --dsn postgresql://user:pass@host:5432/dbname \
        --out report.md

Requires: pandas, sqlalchemy, psycopg2-binary
    pip install pandas sqlalchemy psycopg2-binary
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    detail_df: pd.DataFrame | None = None
    detail_row_limit: int = 20


@dataclass
class DataQualityReport:
    generated_at: datetime = field(default_factory=datetime.utcnow)
    results: list[CheckResult] = field(default_factory=list)

    def add(self, result: CheckResult) -> None:
        self.results.append(result)

    def to_markdown(self) -> str:
        lines = [
            "# FoodIQ — Data Quality Report (Milestone 0)",
            "",
            f"_Generated: {self.generated_at.isoformat()}Z_",
            "",
            "Internal diagnostic only — not part of the portfolio repo.",
            "",
            "## Summary",
            "",
            "| Check | Status |",
            "|---|---|",
        ]
        for r in self.results:
            status = "PASS" if r.passed else "**FAIL**"
            lines.append(f"| {r.name} | {status} |")

        lines.append("")
        lines.append("## Details")
        for r in self.results:
            lines.append("")
            lines.append(f"### {r.name}")
            lines.append("")
            lines.append(r.summary)
            if r.detail_df is not None and not r.detail_df.empty:
                lines.append("")
                lines.append(r.detail_df.head(r.detail_row_limit).to_markdown(index=False))
                if len(r.detail_df) > r.detail_row_limit:
                    lines.append(f"\n_...and {len(r.detail_df) - r.detail_row_limit} more rows._")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Individual checks
# Each check takes an Engine and returns a CheckResult. Keep these pure and
# independent so the eval-harness-style runner (M8) can reuse the pattern.
# ---------------------------------------------------------------------------

def check_null_critical_fields(engine: Engine) -> CheckResult:
    """Orders missing a customer, or order_items missing both a variant and a thali."""
    query = """
        SELECT
            'order.customer_id' AS field, COUNT(*) AS null_count
        FROM order_order
        WHERE customer_id IS NULL
        UNION ALL
        SELECT
            'order_items.variant_id AND thali_id (both null)', COUNT(*)
        FROM order_orderitems
        WHERE variant_id IS NULL AND thali_id IS NULL
        UNION ALL
        SELECT
            'order.grand_total', COUNT(*)
        FROM order_order
        WHERE grand_total IS NULL
    """
    df = pd.read_sql(query, engine)
    total_nulls = int(df["null_count"].sum())
    return CheckResult(
        name="Null critical fields",
        passed=total_nulls == 0,
        summary=f"Found {total_nulls} null(s) across critical fields checked.",
        detail_df=df[df["null_count"] > 0],
    )


def check_duplicate_orders(engine: Engine) -> CheckResult:
    """order_number should be unique (enforced by DB constraint, but verify)."""
    query = """
        SELECT order_number, COUNT(*) AS occurrences
        FROM order_order
        GROUP BY order_number
        HAVING COUNT(*) > 1
        ORDER BY occurrences DESC
    """
    df = pd.read_sql(query, engine)
    return CheckResult(
        name="Duplicate order_number",
        passed=df.empty,
        summary=f"Found {len(df)} order_number value(s) appearing more than once.",
        detail_df=df,
    )


def check_duplicate_order_items(engine: Engine) -> CheckResult:
    """Same variant appearing more than once as a separate row within one order
    (should be one row with quantity > 1, per the unique_order_variant constraint)."""
    query = """
        SELECT order_id, variant_id, COUNT(*) AS row_count
        FROM order_orderitems
        WHERE variant_id IS NOT NULL
        GROUP BY order_id, variant_id
        HAVING COUNT(*) > 1
    """
    df = pd.read_sql(query, engine)
    return CheckResult(
        name="Duplicate order_items rows (same order+variant)",
        passed=df.empty,
        summary=f"Found {len(df)} (order, variant) pair(s) split across multiple rows -- should be impossible given the unique_order_variant constraint, investigate if non-empty.",
        detail_df=df,
    )


def check_outlier_order_values(engine: Engine, z_threshold: float = 4.0) -> CheckResult:
    """Flag orders whose grand_total is a statistical outlier (z-score) or is
    non-positive, which shouldn't happen for a completed/confirmed order."""
    query = """
        SELECT id, order_number, status, grand_total
        FROM order_order
        WHERE grand_total IS NOT NULL
    """
    df = pd.read_sql(query, engine)
    if df.empty:
        return CheckResult(name="Outlier order values", passed=True, summary="No orders found.")

    mean = df["grand_total"].mean()
    std = df["grand_total"].std(ddof=0)
    df["z_score"] = 0.0 if std == 0 else (df["grand_total"] - mean) / std

    outliers = df[
        (df["z_score"].abs() > z_threshold)
        | ((df["grand_total"] <= 0) & (~df["status"].isin(["CANCELLED", "FAILED", "REFUNDED"])))
    ].sort_values("z_score", key=lambda s: s.abs(), ascending=False)

    return CheckResult(
        name="Outlier order values",
        passed=outliers.empty,
        summary=(
            f"mean={mean:.2f}, std={std:.2f}. "
            f"Found {len(outliers)} order(s) with |z| > {z_threshold} or non-positive "
            f"grand_total on a non-cancelled/failed/refunded order."
        ),
        detail_df=outliers[["order_number", "status", "grand_total", "z_score"]],
    )


def check_missing_ratings(engine: Engine) -> CheckResult:
    """Delivered orders with zero ratings attached -- not necessarily a data
    error, but useful signal for how sparse the ratings signal is (matters
    directly for Milestone 2's collaborative filtering)."""
    query = """
        SELECT
            COUNT(*) FILTER (WHERE o.status = 'DELIVERED')           AS delivered_orders,
            COUNT(*) FILTER (
                WHERE o.status = 'DELIVERED' AND r.id IS NOT NULL
            )                                                          AS delivered_orders_with_rating
        FROM order_order o
        LEFT JOIN rating_rating r ON r.order_id = o.id
    """
    df = pd.read_sql(query, engine)
    delivered = int(df.loc[0, "delivered_orders"])
    rated = int(df.loc[0, "delivered_orders_with_rating"])
    coverage = (rated / delivered * 100) if delivered else 0.0

    return CheckResult(
        name="Ratings coverage on delivered orders",
        passed=True,  # informational, not pass/fail
        summary=(
            f"{rated}/{delivered} delivered orders ({coverage:.1f}%) have at least one rating. "
            f"Low coverage means M2's collaborative-filtering signal is sparse -- "
            f"plan to lean more heavily on implicit signals (order counts/recency) "
            f"in the hybrid blend if coverage is under ~20-30%."
        ),
    )


def check_order_item_price_consistency(engine: Engine) -> CheckResult:
    """order_items.total_price should equal quantity * unit_price."""
    query = """
        SELECT id AS order_item_id, order_id, quantity, unit_price, total_price,
               (quantity * unit_price) AS expected_total
        FROM order_orderitems
        WHERE total_price <> (quantity * unit_price)
    """
    df = pd.read_sql(query, engine)
    return CheckResult(
        name="order_items price consistency (quantity * unit_price = total_price)",
        passed=df.empty,
        summary=f"Found {len(df)} order_items row(s) where total_price != quantity * unit_price.",
        detail_df=df,
    )


def check_orphaned_order_items(engine: Engine) -> CheckResult:
    """order_items rows whose order no longer exists -- shouldn't be possible
    given CASCADE on Order, but cheap to verify."""
    query = """
        SELECT oi.id AS order_item_id, oi.order_id
        FROM order_orderitems oi
        LEFT JOIN order_order o ON o.id = oi.order_id
        WHERE o.id IS NULL
    """
    df = pd.read_sql(query, engine)
    return CheckResult(
        name="Orphaned order_items",
        passed=df.empty,
        summary=f"Found {len(df)} order_items row(s) with no matching order.",
        detail_df=df,
    )


CHECKS: list[Callable[[Engine], CheckResult]] = [
    check_null_critical_fields,
    check_duplicate_orders,
    check_duplicate_order_items,
    check_outlier_order_values,
    check_missing_ratings,
    check_order_item_price_consistency,
    check_orphaned_order_items,
]


def run_all_checks(engine: Engine) -> DataQualityReport:
    report = DataQualityReport()
    for check_fn in CHECKS:
        try:
            result = check_fn(engine)
        except Exception as exc:  # noqa: BLE001 -- surface as a failed check, don't crash the whole run
            result = CheckResult(
                name=check_fn.__name__,
                passed=False,
                summary=f"Check raised an exception: {exc!r}",
            )
        report.add(result)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dsn",
        required=True,
        help="Postgres DSN, e.g. postgresql://user:pass@host:5432/dbname",
    )
    parser.add_argument(
        "--out",
        default="data_quality_report.md",
        help="Path to write the markdown report (default: data_quality_report.md)",
    )
    args = parser.parse_args()

    engine = create_engine(args.dsn)
    report = run_all_checks(engine)

    with open(args.out, "w") as f:
        f.write(report.to_markdown())

    failed = [r.name for r in report.results if not r.passed]
    print(f"Report written to {args.out}")
    if failed:
        print(f"FAILED checks: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
