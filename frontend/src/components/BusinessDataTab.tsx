import type { FinanceResponse, MedallionResponse } from "../types";

interface BusinessDataTabProps {
  finance: FinanceResponse | null;
  medallion: MedallionResponse | null;
  rebuilding: boolean;
  onRebuildMedallion: () => void;
}

function fmtGold(copper: number, copperPerGold: number): string {
  return `${(copper / copperPerGold).toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}g`;
}

export function BusinessDataTab({
  finance,
  medallion,
  rebuilding,
  onRebuildMedallion,
}: BusinessDataTabProps) {
  if (!finance) {
    return (
      <div className="p-2 font-ledger text-xs text-[#584433]">
        Loading GAAP statements and Bronze -&gt; Silver -&gt; Gold medallion telemetry...
      </div>
    );
  }

  const cpg = finance.copper_per_gold || 100;
  const inc = finance.income_statement;
  const bs = finance.balance_sheet;
  const cf = finance.cash_flow;
  const m = finance.metrics;
  const balanced = bs.total_assets_copper === bs.total_liabilities_copper + bs.total_equity_copper;

  return (
    <section className="space-y-6">
      {/* Executive Retail Finance Ribbon */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
        <div className="ledger-card p-3">
          <div className="font-display text-[10px] font-bold uppercase tracking-wider text-[#584433]">
            Revenue
          </div>
          <div className="mt-1 font-ledger text-lg font-semibold text-[#241911]">
            {m.revenue_gold.toLocaleString(undefined, { maximumFractionDigits: 1 })}g
          </div>
          <div className="font-ledger text-[11px] text-[#584433]">
            GM {m.gross_margin_pct.toFixed(1)}%
          </div>
        </div>
        <div className="ledger-card p-3">
          <div className="font-display text-[10px] font-bold uppercase tracking-wider text-[#584433]">
            GMROI
          </div>
          <div className="mt-1 font-ledger text-lg font-semibold text-[#241911]">
            {m.gmroi.toFixed(2)}x
          </div>
          <div className="font-ledger text-[11px] text-[#584433]">
            Turn {m.inventory_turnover.toFixed(1)}x
          </div>
        </div>
        <div className="ledger-card p-3">
          <div className="font-display text-[10px] font-bold uppercase tracking-wider text-[#584433]">
            TWAI (Raw / FG)
          </div>
          <div className="mt-1 font-ledger text-base font-semibold text-[#241911]">
            {m.twai_total_gold.toFixed(0)}g
          </div>
          <div className="font-ledger text-[11px] text-[#584433]">
            {m.twai_raw_gold.toFixed(0)}g / {m.twai_fg_gold.toFixed(0)}g
          </div>
        </div>
        <div className="ledger-card p-3">
          <div className="font-display text-[10px] font-bold uppercase tracking-wider text-[#584433]">
            DIO / CCC
          </div>
          <div className="mt-1 font-ledger text-lg font-semibold text-[#241911]">
            {m.dio_total_days.toFixed(1)}d
          </div>
          <div className="font-ledger text-[11px] text-[#584433]">
            Raw {m.dio_raw_days.toFixed(1)}d · FG {m.dio_fg_days.toFixed(1)}d
          </div>
        </div>
        <div className="ledger-card p-3">
          <div className="font-display text-[10px] font-bold uppercase tracking-wider text-[#584433]">
            Fill Rate
          </div>
          <div className="mt-1 font-ledger text-lg font-semibold text-[#2f6e40]">
            {(m.unit_fill_rate * 100).toFixed(1)}%
          </div>
          <div className="font-ledger text-[11px] text-[#584433]">
            Order {(m.order_fill_rate * 100).toFixed(1)}%
          </div>
        </div>
        <div className="ledger-card p-3">
          <div className="font-display text-[10px] font-bold uppercase tracking-wider text-[#584433]">
            Lost Gross Profit
          </div>
          <div className="mt-1 font-ledger text-lg font-semibold text-[#9a241b]">
            {m.lost_gross_profit_gold.toFixed(0)}g
          </div>
          <div className="font-ledger text-[11px] text-[#584433]">
            NWC {m.net_working_capital_gold.toFixed(0)}g
          </div>
        </div>
      </div>

      {/* GAAP Financial Statements (Integer Copper Minor Units, 1 gp = 100 cp) */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="ledger-card p-4">
          <div className="border-b border-[#c2ab89] pb-2">
            <h3 className="font-display text-sm font-bold uppercase tracking-wider text-[#241911]">
              Income Statement (GAAP)
            </h3>
            <p className="font-ledger text-[11px] text-[#584433]">
              Perpetual MWAC costing in integer copper (1 gp = {cpg} cp)
            </p>
          </div>
          <dl className="mt-3 space-y-1.5 font-ledger text-xs text-[#241911]">
            <div className="flex justify-between">
              <dt>Sales Revenue</dt>
              <dd className="font-semibold">{fmtGold(inc.revenue_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between text-[#584433]">
              <dt>Cost of Goods Sold (MWAC)</dt>
              <dd>-{fmtGold(inc.cogs_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between border-t border-[#c2ab89] pt-1.5 font-semibold">
              <dt>Gross Profit</dt>
              <dd className="text-[#2f6e40]">{fmtGold(inc.gross_profit_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between text-[#584433]">
              <dt>Operating Expenses</dt>
              <dd>-{fmtGold(inc.opex_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between border-t-2 border-[#3b2618] pt-1.5 font-bold">
              <dt>Net Income</dt>
              <dd>{fmtGold(inc.net_income_copper, cpg)}</dd>
            </div>
          </dl>
        </div>

        <div className="ledger-card p-4">
          <div className="flex items-start justify-between border-b border-[#c2ab89] pb-2">
            <div>
              <h3 className="font-display text-sm font-bold uppercase tracking-wider text-[#241911]">
                Balance Sheet
              </h3>
              <p className="font-ledger text-[11px] text-[#584433]">
                Assets = Liabilities + Equity
              </p>
            </div>
            <span
              className={`border px-2 py-0.5 font-display text-[10px] font-bold uppercase ${
                balanced
                  ? "border-[#2f6e40] bg-[#e6f0e8] text-[#1f4d2b]"
                  : "border-[#9a241b] bg-[#f8e4e0] text-[#6d140d]"
              }`}
            >
              {balanced ? "Balanced" : "Drift"}
            </span>
          </div>
          <dl className="mt-3 space-y-1.5 font-ledger text-xs text-[#241911]">
            <div className="flex justify-between">
              <dt>Cash</dt>
              <dd>{fmtGold(bs.cash_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>Raw Liquid Inventory</dt>
              <dd>{fmtGold(bs.raw_liquid_inventory_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>Finished Goods Inventory</dt>
              <dd>{fmtGold(bs.finished_goods_inventory_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>Storage Equipment (CapEx)</dt>
              <dd>{fmtGold(bs.storage_equipment_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between border-t border-[#c2ab89] pt-1.5 font-bold">
              <dt>Total Assets</dt>
              <dd>{fmtGold(bs.total_assets_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between text-[#584433]">
              <dt>Paid-In Capital + Retained Earnings</dt>
              <dd>{fmtGold(bs.total_equity_copper, cpg)}</dd>
            </div>
          </dl>
        </div>

        <div className="ledger-card p-4">
          <div className="flex items-start justify-between border-b border-[#c2ab89] pb-2">
            <div>
              <h3 className="font-display text-sm font-bold uppercase tracking-wider text-[#241911]">
                Cash Flow Statement
              </h3>
              <p className="font-ledger text-[11px] text-[#584433]">
                Direct vs. Indirect Operating Cash Flow
              </p>
            </div>
            <span
              className={`border px-2 py-0.5 font-display text-[10px] font-bold uppercase ${
                cf.reconciled
                  ? "border-[#2f6e40] bg-[#e6f0e8] text-[#1f4d2b]"
                  : "border-[#9a241b] bg-[#f8e4e0] text-[#6d140d]"
              }`}
            >
              {cf.reconciled ? "Reconciled" : "Mismatch"}
            </span>
          </div>
          <dl className="mt-3 space-y-1.5 font-ledger text-xs text-[#241911]">
            <div className="flex justify-between">
              <dt>Operating Cash Flow (Direct)</dt>
              <dd className="font-semibold">
                {fmtGold(cf.operating_cash_flow_direct_copper, cpg)}
              </dd>
            </div>
            <div className="flex justify-between text-[#584433]">
              <dt>Operating Cash Flow (Indirect)</dt>
              <dd>{fmtGold(cf.operating_cash_flow_indirect_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>Investing Cash Flow (CapEx)</dt>
              <dd>{fmtGold(cf.investing_cash_flow_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>Financing Cash Flow (Seed)</dt>
              <dd>{fmtGold(cf.financing_cash_flow_copper, cpg)}</dd>
            </div>
            <div className="flex justify-between border-t-2 border-[#3b2618] pt-1.5 font-bold">
              <dt>Net Cash Change</dt>
              <dd>{fmtGold(cf.net_cash_change_copper, cpg)}</dd>
            </div>
          </dl>
        </div>
      </div>

      {/* Event-Sourced Local Medallion Pipeline (Bronze -> Silver -> Gold) */}
      <div className="ledger-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#c2ab89] pb-3">
          <div>
            <h3 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
              Local Medallion Pipeline (Bronze -&gt; Silver -&gt; Gold)
            </h3>
            <p className="mt-0.5 text-xs text-[#584433]">
              Validates Bronze rows in SQLite WAL with Pydantic v2 contracts, quarantines malformed
              records, and rebuilds Gold marts idempotently with SHA-256 checksums.
            </p>
          </div>
          <button
            type="button"
            disabled={rebuilding}
            onClick={onRebuildMedallion}
            className="btn-brass px-3 py-1.5 font-display text-xs font-bold uppercase tracking-wide disabled:opacity-40"
          >
            {rebuilding ? "Rebuilding..." : "Rebuild from Bronze"}
          </button>
        </div>

        {medallion && (
          <div className="mt-4 space-y-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
                <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                  Bronze Immutable Rows
                </div>
                <div className="mt-1 font-ledger text-xs text-[#241911]">
                  Journal: <strong>{medallion.summary.bronze_journal_rows}</strong> · Visits:{" "}
                  <strong>{medallion.summary.bronze_visit_rows}</strong> · Demand:{" "}
                  <strong>{medallion.summary.bronze_demand_rows}</strong>
                </div>
              </div>
              <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
                <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                  Silver Typed + Quarantine
                </div>
                <div className="mt-1 font-ledger text-xs text-[#241911]">
                  Visits: <strong>{medallion.summary.silver_visit_rows}</strong> · Ledger:{" "}
                  <strong>{medallion.summary.silver_ledger_rows}</strong> · Quarantined:{" "}
                  <strong className={medallion.summary.quarantined_rows > 0 ? "text-[#9a241b]" : ""}>
                    {medallion.summary.quarantined_rows}
                  </strong>
                </div>
              </div>
              <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
                <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                  Gold Mart SHA-256
                </div>
                <div className="mt-1 truncate font-ledger text-xs font-semibold text-[#241911]">
                  {medallion.summary.gold_sha256.slice(0, 20)}...
                </div>
              </div>
              <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
                <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                  Gold P&amp;L vs. General Ledger
                </div>
                <div
                  className={`mt-1 font-ledger text-xs font-bold ${
                    medallion.summary.pnl_reconciles_with_gl ? "text-[#2f6e40]" : "text-[#9a241b]"
                  }`}
                >
                  {medallion.summary.pnl_reconciles_with_gl
                    ? "Reconciled to the Copper"
                    : "Reconciliation Mismatch"}
                </div>
              </div>
            </div>

            {medallion.summary.class_telemetry.length > 0 && (
              <div className="overflow-x-auto border border-[#8f7758]">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b-2 border-[#3b2618] bg-[#ebe0c9] font-display uppercase tracking-wider text-[#241911]">
                      <th className="px-3 py-2">Gold Class Mart</th>
                      <th className="px-3 py-2 text-right">Visits</th>
                      <th className="px-3 py-2 text-right">Purchases</th>
                      <th className="px-3 py-2 text-right">Conversion</th>
                      <th className="px-3 py-2 text-right">Avg Price</th>
                      <th className="px-3 py-2 text-right">Mean Brier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#d4c2a3] text-[#241911]">
                    {medallion.summary.class_telemetry.map((row, idx) => (
                      <tr
                        key={row.character_class}
                        className={idx % 2 === 1 ? "bg-[#f3ead6]/65" : ""}
                      >
                        <td className="px-3 py-1.5 font-semibold">{row.character_class}</td>
                        <td className="px-3 py-1.5 text-right font-ledger">{row.visits}</td>
                        <td className="px-3 py-1.5 text-right font-ledger">{row.purchases}</td>
                        <td className="px-3 py-1.5 text-right font-ledger">
                          {(row.conversion_rate * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-1.5 text-right font-ledger">
                          {row.avg_price_gold.toFixed(1)}g
                        </td>
                        <td className="px-3 py-1.5 text-right font-ledger">
                          {row.mean_brier.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Per-SKU GMROI & Velocity */}
      {m.sku_metrics.length > 0 && (
        <div className="ledger-card p-4">
          <div className="mb-3 border-b border-[#c2ab89] pb-2">
            <h3 className="font-display text-sm font-bold uppercase tracking-wider text-[#241911]">
              SKU GMROI, Velocity &amp; Lost Opportunity Cost
            </h3>
          </div>
          <div className="overflow-x-auto border border-[#8f7758]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b-2 border-[#3b2618] bg-[#ebe0c9] font-display uppercase tracking-wider text-[#241911]">
                  <th className="px-3 py-2">SKU</th>
                  <th className="px-3 py-2 text-right">Sold</th>
                  <th className="px-3 py-2 text-right">Revenue</th>
                  <th className="px-3 py-2 text-right">COGS</th>
                  <th className="px-3 py-2 text-right">Gross Profit</th>
                  <th className="px-3 py-2 text-right">GMROI</th>
                  <th className="px-3 py-2 text-right">Fill Rate</th>
                  <th className="px-3 py-2 text-right">Lost GP</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#d4c2a3] text-[#241911]">
                {m.sku_metrics.slice(0, 12).map((row, idx) => (
                  <tr key={row.sku} className={idx % 2 === 1 ? "bg-[#f3ead6]/65" : ""}>
                    <td className="px-3 py-1.5 font-semibold">
                      {row.potion_name}{" "}
                      <span className="font-ledger text-[10px] text-[#584433]">({row.sku})</span>
                    </td>
                    <td className="px-3 py-1.5 text-right font-ledger">{row.units_sold}</td>
                    <td className="px-3 py-1.5 text-right font-ledger">
                      {row.revenue_gold.toFixed(1)}g
                    </td>
                    <td className="px-3 py-1.5 text-right font-ledger">
                      {row.cogs_gold.toFixed(1)}g
                    </td>
                    <td className="px-3 py-1.5 text-right font-ledger text-[#2f6e40]">
                      {row.gross_profit_gold.toFixed(1)}g
                    </td>
                    <td className="px-3 py-1.5 text-right font-ledger font-semibold">
                      {row.gmroi.toFixed(2)}x
                    </td>
                    <td className="px-3 py-1.5 text-right font-ledger">
                      {(row.unit_fill_rate * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-1.5 text-right font-ledger text-[#9a241b]">
                      {row.lost_gross_profit_gold.toFixed(1)}g
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
