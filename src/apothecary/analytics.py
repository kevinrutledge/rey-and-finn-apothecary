"""Retail operations and working capital analytics derived strictly from the SQLite WAL ledger."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from apothecary.ledger import COPPER_PER_GOLD, ApothecaryLedger

__all__ = [
    "MS_PER_VIRTUAL_DAY",
    "BusinessMetricsReport",
    "SkuVelocityMetric",
    "compute_business_metrics",
    "compute_business_metrics_in_conn",
]

# 1 virtual day = 12 two-hour ticks = 86,400,000 ms.
MS_PER_VIRTUAL_DAY = 86_400_000


@dataclass(frozen=True)
class SkuVelocityMetric:
    sku: str
    potion_name: str
    units_sold: int
    revenue_gold: float
    cogs_gold: float
    gross_profit_gold: float
    twai_gold: float
    gmroi: float
    gp_per_day: float
    unit_fill_rate: float
    stockout_units: int
    lost_gross_profit_gold: float


@dataclass(frozen=True)
class BusinessMetricsReport:
    elapsed_virtual_days: float
    revenue_gold: float
    cogs_gold: float
    gross_profit_gold: float
    gross_margin_pct: float
    net_working_capital_gold: float
    cash_liquidity_share: float
    twai_raw_gold: float
    twai_fg_gold: float
    twai_total_gold: float
    inventory_turnover: float
    dio_raw_days: float
    dio_fg_days: float
    dio_total_days: float
    ccc_days: float
    gmroi: float
    unit_fill_rate: float
    order_fill_rate: float
    lost_revenue_gold: float
    lost_gross_profit_gold: float
    sku_metrics: list[SkuVelocityMetric]


def integrate_twai_copper(
    events: list[tuple[int, int]],
    *,
    start_ts_ms: int,
    end_ts_ms: int,
) -> float:
    """Exact time-weighted average carrying cost across [start_ts_ms, end_ts_ms]."""
    span = max(1, end_ts_ms - start_ts_ms)
    running = 0
    cursor_ts = start_ts_ms
    area = 0.0
    for ts_ms, delta in events:
        if ts_ms < start_ts_ms:
            running += delta
            continue
        if ts_ms > end_ts_ms:
            break
        if ts_ms > cursor_ts:
            area += running * (ts_ms - cursor_ts)
            cursor_ts = ts_ms
        running += delta
    if end_ts_ms > cursor_ts:
        area += running * (end_ts_ms - cursor_ts)
    return max(0.0, area / float(span))


def compute_business_metrics(
    ledger: ApothecaryLedger,
    *,
    start_ts_ms: int = 0,
    end_ts_ms: int | None = None,
) -> BusinessMetricsReport:
    """Compute retail finance and velocity metrics reconciled to the GAAP ledger over [start_ts_ms, end_ts_ms]."""
    with ledger.read_conn() as conn:
        return compute_business_metrics_in_conn(
            ledger, conn, start_ts_ms=start_ts_ms, end_ts_ms=end_ts_ms
        )


def compute_business_metrics_in_conn(
    ledger: ApothecaryLedger,
    conn: sqlite3.Connection,
    *,
    start_ts_ms: int = 0,
    end_ts_ms: int | None = None,
) -> BusinessMetricsReport:
    """Compute retail finance and velocity metrics reconciled to the GAAP ledger inside an existing DB transaction."""
    if True:
        max_ts_row = conn.execute(
            """
            SELECT MAX(ts) AS max_ts FROM (
                SELECT COALESCE(MAX(virtual_ts_ms), 0) AS ts FROM journal_entries
                UNION ALL
                SELECT COALESCE(MAX(virtual_ts_ms), 0) AS ts FROM demand_events
            )
            """
        ).fetchone()
        inferred_end = int(max_ts_row["max_ts"]) if max_ts_row is not None else 0
        final_end = max(start_ts_ms + 1, end_ts_ms if end_ts_ms is not None else max(inferred_end, MS_PER_VIRTUAL_DAY))
        elapsed_days = max(1.0 / 12.0, (final_end - start_ts_ms) / float(MS_PER_VIRTUAL_DAY))

        pnl = ledger.income_statement_in_conn(conn, start_ts_ms=start_ts_ms, end_ts_ms=final_end)
        bs = ledger.balance_sheet_in_conn(conn, as_of_ts_ms=final_end)

        # Raw liquid & finished goods carrying cost event streams for exact TWAI integration.
        raw_events = [
            (int(r["ts"]), int(r["delta"]))
            for r in conn.execute(
                """
                SELECT je.virtual_ts_ms AS ts, gp.amount_copper AS delta
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE a.code = 'raw_liquid_inventory'
                ORDER BY je.virtual_ts_ms ASC, je.id ASC
                """
            )
        ]
        fg_events = [
            (int(r["ts"]), int(r["delta"]))
            for r in conn.execute(
                """
                SELECT je.virtual_ts_ms AS ts, gp.amount_copper AS delta
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE a.code = 'finished_goods_inventory'
                ORDER BY je.virtual_ts_ms ASC, je.id ASC
                """
            )
        ]
        total_inv_events = sorted(raw_events + fg_events, key=lambda x: x[0])

        twai_raw_cp = integrate_twai_copper(raw_events, start_ts_ms=start_ts_ms, end_ts_ms=final_end)
        twai_fg_cp = integrate_twai_copper(fg_events, start_ts_ms=start_ts_ms, end_ts_ms=final_end)
        twai_total_cp = integrate_twai_copper(total_inv_events, start_ts_ms=start_ts_ms, end_ts_ms=final_end)

        # Cost of raw liquid transferred into brewing over the period (denominator for DIO_raw).
        bottled_row = conn.execute(
            """
            SELECT COALESCE(SUM(gp.amount_copper), 0) AS cost_bottled
            FROM gold_postings gp
            JOIN accounts a ON a.id = gp.account_id
            JOIN journal_entries je ON je.id = gp.journal_entry_id
            WHERE a.code = 'finished_goods_inventory'
              AND je.entry_type = 'BREW'
              AND je.virtual_ts_ms BETWEEN ? AND ?
            """,
            (start_ts_ms, final_end),
        ).fetchone()
        cost_bottled_cp = int(bottled_row["cost_bottled"]) if bottled_row is not None else 0

        # Demand / stockout metrics from persisted demand_events.
        dem_row = conn.execute(
            """
            SELECT
                COALESCE(SUM(qty_demanded), 0) AS dem_units,
                COALESCE(SUM(qty_fulfilled), 0) AS ful_units,
                COUNT(*) AS total_orders,
                COALESCE(SUM(CASE WHEN qty_fulfilled = qty_demanded THEN 1 ELSE 0 END), 0) AS full_orders,
                COALESCE(SUM((qty_demanded - qty_fulfilled) * unit_price_gold * ?), 0) AS lost_rev_cp,
                COALESCE(SUM((qty_demanded - qty_fulfilled) * MAX(0, unit_price_gold * ? - est_unit_cost_copper)), 0) AS lost_gp_cp
            FROM demand_events
            WHERE virtual_ts_ms BETWEEN ? AND ?
            """,
            (COPPER_PER_GOLD, COPPER_PER_GOLD, start_ts_ms, final_end),
        ).fetchone()
        dem_units = int(dem_row["dem_units"]) if dem_row is not None else 0
        ful_units = int(dem_row["ful_units"]) if dem_row is not None else 0
        total_orders = int(dem_row["total_orders"]) if dem_row is not None else 0
        full_orders = int(dem_row["full_orders"]) if dem_row is not None else 0
        lost_rev_cp = int(dem_row["lost_rev_cp"]) if dem_row is not None else 0
        lost_gp_cp = int(dem_row["lost_gp_cp"]) if dem_row is not None else 0

        # Per-SKU velocity & GMROI breakdown.
        recipes = conn.execute("SELECT sku, name FROM potion_recipes ORDER BY sku").fetchall()
        sku_metrics: list[SkuVelocityMetric] = []
        for rec in recipes:
            sku = str(rec["sku"])
            name = str(rec["name"])
            sale_row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(quantity), 0) AS units,
                    COALESCE(SUM(line_item_total), 0) AS rev_gold,
                    COALESCE(SUM(cogs_copper), 0) AS cogs_cp
                FROM order_line_items
                WHERE sku = ? AND virtual_ts_ms BETWEEN ? AND ?
                """,
                (sku, start_ts_ms, final_end),
            ).fetchone()
            units = int(sale_row["units"]) if sale_row is not None else 0
            rev_g = float(sale_row["rev_gold"]) if sale_row is not None else 0.0
            cogs_g = (int(sale_row["cogs_cp"]) if sale_row is not None else 0) / float(COPPER_PER_GOLD)
            gp_g = rev_g - cogs_g

            sku_inv_events = [
                (int(r["ts"]), int(r["delta"]))
                for r in conn.execute(
                    """
                    SELECT je.virtual_ts_ms AS ts, pl.delta_cost_copper AS delta
                    FROM potion_ledger pl
                    JOIN journal_entries je ON je.id = pl.journal_entry_id
                    WHERE pl.sku = ?
                    ORDER BY je.virtual_ts_ms ASC, je.id ASC
                    """,
                    (sku,),
                )
            ]
            sku_twai_g = integrate_twai_copper(
                sku_inv_events, start_ts_ms=start_ts_ms, end_ts_ms=final_end
            ) / float(COPPER_PER_GOLD)
            sku_gmroi = gp_g / sku_twai_g if sku_twai_g > 1e-6 else 0.0

            s_dem = conn.execute(
                """
                SELECT
                    COALESCE(SUM(qty_demanded), 0) AS dem,
                    COALESCE(SUM(qty_fulfilled), 0) AS ful,
                    COALESCE(SUM((qty_demanded - qty_fulfilled) * MAX(0, unit_price_gold * ? - est_unit_cost_copper)), 0) AS lost_gp_cp
                FROM demand_events
                WHERE sku = ? AND virtual_ts_ms BETWEEN ? AND ?
                """,
                (COPPER_PER_GOLD, sku, start_ts_ms, final_end),
            ).fetchone()
            s_dem_u = int(s_dem["dem"]) if s_dem is not None else 0
            s_ful_u = int(s_dem["ful"]) if s_dem is not None else 0
            s_lost_gp_g = (int(s_dem["lost_gp_cp"]) if s_dem is not None else 0) / float(COPPER_PER_GOLD)

            sku_metrics.append(
                SkuVelocityMetric(
                    sku=sku,
                    potion_name=name,
                    units_sold=units,
                    revenue_gold=round(rev_g, 2),
                    cogs_gold=round(cogs_g, 2),
                    gross_profit_gold=round(gp_g, 2),
                    twai_gold=round(sku_twai_g, 2),
                    gmroi=round(sku_gmroi, 3),
                    gp_per_day=round(gp_g / elapsed_days, 2),
                    unit_fill_rate=round(s_ful_u / s_dem_u, 4) if s_dem_u > 0 else 1.0,
                    stockout_units=max(0, s_dem_u - s_ful_u),
                    lost_gross_profit_gold=round(s_lost_gp_g, 2),
                )
            )

    rev_gold = pnl.revenue_copper / float(COPPER_PER_GOLD)
    cogs_gold = pnl.cogs_copper / float(COPPER_PER_GOLD)
    gp_gold = pnl.gross_profit_copper / float(COPPER_PER_GOLD)
    gm_pct = (gp_gold / rev_gold * 100.0) if rev_gold > 0.0 else 0.0

    nwc_cp = bs.cash_copper + bs.raw_liquid_inventory_copper + bs.finished_goods_inventory_copper
    nwc_gold = nwc_cp / float(COPPER_PER_GOLD)
    cash_share = (bs.cash_copper / float(nwc_cp)) if nwc_cp > 0 else 1.0

    twai_raw_g = twai_raw_cp / float(COPPER_PER_GOLD)
    twai_fg_g = twai_fg_cp / float(COPPER_PER_GOLD)
    twai_total_g = twai_total_cp / float(COPPER_PER_GOLD)

    turnover = (cogs_gold / twai_total_g) if twai_total_g > 1e-6 else 0.0
    dio_total = (twai_total_g / cogs_gold * elapsed_days) if cogs_gold > 1e-6 else 0.0
    dio_fg = (twai_fg_g / cogs_gold * elapsed_days) if cogs_gold > 1e-6 else 0.0
    bottled_gold = cost_bottled_cp / float(COPPER_PER_GOLD)
    dio_raw = (twai_raw_g / bottled_gold * elapsed_days) if bottled_gold > 1e-6 else 0.0
    # Cash-and-carry retail (DSO=0) with upfront barrel payments (DPO=0) => CCC = DIO_total.
    ccc_days = dio_total
    gmroi = (gp_gold / twai_total_g) if twai_total_g > 1e-6 else 0.0

    return BusinessMetricsReport(
        elapsed_virtual_days=round(elapsed_days, 2),
        revenue_gold=round(rev_gold, 2),
        cogs_gold=round(cogs_gold, 2),
        gross_profit_gold=round(gp_gold, 2),
        gross_margin_pct=round(gm_pct, 2),
        net_working_capital_gold=round(nwc_gold, 2),
        cash_liquidity_share=round(cash_share, 4),
        twai_raw_gold=round(twai_raw_g, 2),
        twai_fg_gold=round(twai_fg_g, 2),
        twai_total_gold=round(twai_total_g, 2),
        inventory_turnover=round(turnover, 3),
        dio_raw_days=round(dio_raw, 2),
        dio_fg_days=round(dio_fg, 2),
        dio_total_days=round(dio_total, 2),
        ccc_days=round(ccc_days, 2),
        gmroi=round(gmroi, 3),
        unit_fill_rate=round(ful_units / dem_units, 4) if dem_units > 0 else 1.0,
        order_fill_rate=round(full_orders / total_orders, 4) if total_orders > 0 else 1.0,
        lost_revenue_gold=round(lost_rev_cp / float(COPPER_PER_GOLD), 2),
        lost_gross_profit_gold=round(lost_gp_cp / float(COPPER_PER_GOLD), 2),
        sku_metrics=sorted(sku_metrics, key=lambda m: m.gross_profit_gold, reverse=True),
    )
