import { useState } from "react";

import type { ConcurrencySuiteReport } from "../types";

interface ConcurrencyTabProps {
  report: ConcurrencySuiteReport | null;
  running: boolean;
  onRunStressTest: (workers: number) => void;
}

export function ConcurrencyTab({ report, running, onRunStressTest }: ConcurrencyTabProps) {
  const [workers, setWorkers] = useState(12);

  return (
    <section className="space-y-6">
      <div className="ledger-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#c2ab89] pb-3">
          <div>
            <h3 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
              SQLite WAL Concurrency &amp; Isolation Stress Lab
            </h3>
            <p className="mt-0.5 text-xs text-[#584433]">
              Launches synchronized <code className="font-ledger">threading.Barrier</code> storms
              against isolated WAL databases to verify zero oversells, zero overdrafts, idempotent
              retries, snapshot isolation, and <code className="font-ledger">BEGIN IMMEDIATE</code>{" "}
              vs. <code className="font-ledger">BEGIN DEFERRED</code> lock upgrades.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              aria-label="Concurrent worker count"
              value={workers}
              onChange={(e) => setWorkers(Number(e.target.value))}
              className="ledger-select border border-[#584433] bg-[#faf4e6] px-2.5 py-1 font-ledger text-xs text-[#241911]"
            >
              <option value={8}>8 Workers</option>
              <option value={12}>12 Workers</option>
              <option value={16}>16 Workers</option>
              <option value={24}>24 Workers</option>
            </select>
            <button
              type="button"
              disabled={running}
              onClick={() => onRunStressTest(workers)}
              className="btn-ink px-3.5 py-1.5 font-display text-xs font-bold uppercase tracking-wide disabled:opacity-40"
            >
              {running ? "Running Barrier Storms..." : "Run Stress Suite (5 Scenarios)"}
            </button>
          </div>
        </div>

        {!report ? (
          <div className="mt-4 border border-dashed border-[#b8a282] bg-[#f4ecd8] p-4 font-ledger text-xs text-[#584433]">
            Click <strong>Run Stress Suite (5 Scenarios)</strong> to run live races synchronized on
            a barrier across Oversell, Overdraft, Idempotency Retry Storm, Mixed WAL Readers and
            Writers, and the <code>BEGIN DEFERRED</code> negative control.
          </div>
        ) : (
          <div className="mt-4 space-y-5">
            <div className="overflow-x-auto border border-[#8f7758]">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b-2 border-[#3b2618] bg-[#ebe0c9] font-display uppercase tracking-wider text-[#241911]">
                    <th className="px-3 py-2">Scenario</th>
                    <th className="px-3 py-2">Outcome</th>
                    <th className="px-3 py-2 text-right">p50 / p95 / p99 (ms)</th>
                    <th className="px-3 py-2 text-right">Throughput</th>
                    <th className="px-3 py-2 text-right">SQLITE_BUSY</th>
                    <th className="px-3 py-2 text-right">Invariants</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#d4c2a3] text-[#241911]">
                  <tr>
                    <td className="px-3 py-2 font-semibold">1. Oversell Race</td>
                    <td className="px-3 py-2 font-ledger">
                      {report.oversell.succeeded} sold / {report.oversell.rejected} rejected (final
                      stock {report.oversell.final_stock})
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.oversell.latency.p50_ms.toFixed(2)} /{" "}
                      {report.oversell.latency.p95_ms.toFixed(2)} /{" "}
                      {report.oversell.latency.p99_ms.toFixed(2)}
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.oversell.latency.writes_per_sec.toFixed(0)} w/s
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.oversell.sqlite_busy_errors}
                    </td>
                    <td className="px-3 py-2 text-right font-ledger font-bold text-[#2f6e40]">
                      {report.oversell.invariants_ok ? "PASS" : "FAIL"}
                    </td>
                  </tr>
                  <tr className="bg-[#f3ead6]/65">
                    <td className="px-3 py-2 font-semibold">2. Overdraft Race</td>
                    <td className="px-3 py-2 font-ledger">
                      {report.overdraft.succeeded} bought / {report.overdraft.rejected} rejected
                      (cash {report.overdraft.final_cash_gold}g)
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.overdraft.latency.p50_ms.toFixed(2)} /{" "}
                      {report.overdraft.latency.p95_ms.toFixed(2)} /{" "}
                      {report.overdraft.latency.p99_ms.toFixed(2)}
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.overdraft.latency.writes_per_sec.toFixed(0)} w/s
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.overdraft.sqlite_busy_errors}
                    </td>
                    <td className="px-3 py-2 text-right font-ledger font-bold text-[#2f6e40]">
                      {report.overdraft.invariants_ok ? "PASS" : "FAIL"}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-3 py-2 font-semibold">3. Idempotency Retry Storm</td>
                    <td className="px-3 py-2 font-ledger">
                      {report.idempotency_storm.fresh_commits} fresh /{" "}
                      {report.idempotency_storm.replayed_commits} replayed (stock{" "}
                      {report.idempotency_storm.final_stock})
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.idempotency_storm.latency.p50_ms.toFixed(2)} /{" "}
                      {report.idempotency_storm.latency.p95_ms.toFixed(2)} /{" "}
                      {report.idempotency_storm.latency.p99_ms.toFixed(2)}
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.idempotency_storm.latency.writes_per_sec.toFixed(0)} w/s
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.idempotency_storm.sqlite_busy_errors}
                    </td>
                    <td className="px-3 py-2 text-right font-ledger font-bold text-[#2f6e40]">
                      {report.idempotency_storm.invariants_ok ? "PASS" : "FAIL"}
                    </td>
                  </tr>
                  <tr className="bg-[#f3ead6]/65">
                    <td className="px-3 py-2 font-semibold">4. Mixed WAL Readers and Writers</td>
                    <td className="px-3 py-2 font-ledger">
                      {report.mixed_rw.writes_committed} writes · {report.mixed_rw.reads_completed}{" "}
                      reads · {report.mixed_rw.torn_reads} torn reads
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">
                      W {report.mixed_rw.writer_p95_ms.toFixed(2)} / R{" "}
                      {report.mixed_rw.reader_p95_ms.toFixed(2)} (p95)
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">WAL MVCC</td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.mixed_rw.sqlite_busy_snapshot_errors}
                    </td>
                    <td className="px-3 py-2 text-right font-ledger font-bold text-[#2f6e40]">
                      {report.mixed_rw.invariants_ok ? "PASS" : "FAIL"}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-3 py-2 font-semibold">
                      5. Negative Control (IMMEDIATE vs DEFERRED)
                    </td>
                    <td className="px-3 py-2 font-ledger">
                      BEGIN IMMEDIATE: <strong>{report.deferred_control.immediate_busy_snapshot_errors}</strong>{" "}
                      snapshot conflicts · BEGIN DEFERRED:{" "}
                      <strong className="text-[#9a241b]">
                        {report.deferred_control.deferred_busy_snapshot_errors}
                      </strong>{" "}
                      SQLITE_BUSY_SNAPSHOT
                    </td>
                    <td className="px-3 py-2 text-right font-ledger">-</td>
                    <td className="px-3 py-2 text-right font-ledger">Lock Upgrade Proof</td>
                    <td className="px-3 py-2 text-right font-ledger">
                      {report.deferred_control.immediate_busy_snapshot_errors} vs{" "}
                      {report.deferred_control.deferred_busy_snapshot_errors}
                    </td>
                    <td className="px-3 py-2 text-right font-ledger font-bold text-[#2f6e40]">
                      {report.deferred_control.immediate_busy_snapshot_errors === 0 ? "PASS" : "FAIL"}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            {report.sync_comparison && (
              <div className="grid gap-3 sm:grid-cols-3">
                <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
                  <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                    synchronous = FULL (Strict fsync)
                  </div>
                  <div className="mt-1 font-ledger text-xs text-[#241911]">
                    p50 {report.sync_comparison.full_p50_ms.toFixed(2)}ms · p95{" "}
                    {report.sync_comparison.full_p95_ms.toFixed(2)}ms ·{" "}
                    <strong>{report.sync_comparison.full_writes_per_sec.toFixed(0)} w/s</strong>
                  </div>
                </div>
                <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
                  <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                    synchronous = NORMAL (WAL Fast)
                  </div>
                  <div className="mt-1 font-ledger text-xs text-[#241911]">
                    p50 {report.sync_comparison.normal_p50_ms.toFixed(2)}ms · p95{" "}
                    {report.sync_comparison.normal_p95_ms.toFixed(2)}ms ·{" "}
                    <strong>{report.sync_comparison.normal_writes_per_sec.toFixed(0)} w/s</strong>
                  </div>
                </div>
                <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
                  <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                    PRAGMA wal_checkpoint(PASSIVE)
                  </div>
                  <div className="mt-1 font-ledger text-xs text-[#241911]">
                    Frames flushed:{" "}
                    <strong>
                      {report.sync_comparison.wal_frames_checkpointed} /{" "}
                      {report.sync_comparison.wal_frames_before_checkpoint}
                    </strong>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
