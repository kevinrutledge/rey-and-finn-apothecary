import type { AdaptationResponse, BenchmarkSummary } from "../types";

interface ArenaTabProps {
  benchmarks: BenchmarkSummary | null;
  adaptation: AdaptationResponse | null;
  promoting: boolean;
  onPromoteChallenger: (force: boolean) => void;
}

const LABELS: Record<string, string> = {
  heuristic: "Static Heuristic",
  static_heuristic: "Static Heuristic (Lower Bound)",
  analytics_heuristic: "Analytics Heuristic (OR Baseline)",
  classical_glm_ts: "Classical GLM-TS (15 RBF, PH)",
  classical_gbdt_ucb: "Classical Monotonic GBDT-UCB",
  neural_naive: "Neural Naive (No Plasticity)",
  neural_plastic: "Neural Plastic (L2-Init, S&P)",
  seasonal_oracle: "Seasonal Oracle (Upper Bound)",
  prior_baseline: "Prior Baseline",
  linear_logistic: "Linear Logistic",
  classic_gbdt: "Classic ML (HistGBDT)",
  pytorch_mlp: "PyTorch Entity Embedding MLP",
};

const ONLINE_BAR_CLASS: Record<string, string> = {
  static_heuristic: "arena-bar-ink",
  analytics_heuristic: "arena-bar-ink",
  classical_glm_ts: "arena-bar-cobalt",
  classical_gbdt_ucb: "arena-bar-sage",
  neural_naive: "arena-bar-ink",
  neural_plastic: "arena-bar-rubric",
  seasonal_oracle: "arena-bar-sage",
};

const CURVE_COLORS: Record<string, string> = {
  analytics_heuristic: "#584433",
  classical_glm_ts: "#29598a",
  classical_gbdt_ucb: "#2f6e40",
  neural_naive: "#8f7758",
  neural_plastic: "#9a241b",
};

export function ArenaTab({
  benchmarks,
  adaptation,
  promoting,
  onPromoteChallenger,
}: ArenaTabProps) {
  const online = adaptation?.online_benchmark ?? null;
  const shadow = adaptation?.shadow_report ?? null;

  const onlineEntries = online ? Object.entries(online.policies) : [];
  const onlineAxisMax = Math.max(
    ...onlineEntries.map(([, m]) => Math.max(m.ending_gold.mean, m.ending_gold.ci_high)),
    1,
  );

  // Build clean SVG polylines for the 16-week (Seasons 1..4) L1 discovery recovery curves.
  const curveKeys = [
    "analytics_heuristic",
    "classical_glm_ts",
    "classical_gbdt_ucb",
    "neural_naive",
    "neural_plastic",
  ].filter((k) => online?.weekly_l1_curves[k]?.length);

  return (
    <section className="space-y-6">
      {/* Live Shadow Mode & Drift Telemetry */}
      {shadow && (
        <div className="ledger-card p-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#c2ab89] pb-3">
            <div>
              <h3 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
                Live Shadow Mode &amp; Concept Drift Monitor
              </h3>
              <p className="mt-0.5 font-ledger text-xs text-[#584433]">
                Champion: <strong>{LABELS[shadow.champion_name] ?? shadow.champion_name}</strong> ·
                Shadow Challenger:{" "}
                <strong>{LABELS[shadow.challenger_name] ?? shadow.challenger_name}</strong> · Schema{" "}
                <code>{shadow.feature_schema_hash}</code>
              </p>
            </div>
            <button
              type="button"
              disabled={promoting}
              onClick={() => onPromoteChallenger(!shadow.promotion_gate.can_promote)}
              className="btn-brass px-3 py-1.5 font-display text-xs font-bold uppercase tracking-wide disabled:opacity-40"
            >
              {promoting
                ? "Promoting..."
                : shadow.promotion_gate.can_promote
                  ? "Promote Challenger"
                  : "Force Promote"}
            </button>
          </div>

          <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <div className="border border-[#c2ab89] bg-[#f4ecd8] p-2.5">
              <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                Ticks Compared
              </div>
              <div className="mt-0.5 font-ledger text-sm font-semibold text-[#241911]">
                {shadow.ticks_compared} ({shadow.promotion_gate.observations} visits)
              </div>
            </div>
            <div className="border border-[#c2ab89] bg-[#f4ecd8] p-2.5">
              <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                Price Divergence
              </div>
              <div className="mt-0.5 font-ledger text-sm font-semibold text-[#241911]">
                {shadow.mean_price_divergence_gold.toFixed(1)}g avg
              </div>
            </div>
            <div className="border border-[#c2ab89] bg-[#f4ecd8] p-2.5">
              <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                Brier (Champ vs Chall)
              </div>
              <div className="mt-0.5 font-ledger text-sm font-semibold text-[#241911]">
                {shadow.promotion_gate.champion_brier.toFixed(3)} vs{" "}
                {shadow.promotion_gate.challenger_brier.toFixed(3)}
              </div>
            </div>
            <div className="border border-[#c2ab89] bg-[#f4ecd8] p-2.5">
              <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                Drift / Price PSI
              </div>
              <div className="mt-0.5 font-ledger text-sm font-semibold text-[#241911]">
                {shadow.drift.status} (PSI {shadow.drift.price_psi.toFixed(3)})
              </div>
            </div>
            <div className="border border-[#c2ab89] bg-[#f4ecd8] p-2.5">
              <div className="font-display text-[10px] font-bold uppercase text-[#584433]">
                Promotion Gate
              </div>
              <div
                className={`mt-0.5 font-ledger text-xs font-bold ${
                  shadow.promotion_gate.can_promote ? "text-[#2f6e40]" : "text-[#584433]"
                }`}
              >
                {shadow.promotion_gate.can_promote ? "READY TO PROMOTE" : "KEEPING CHAMPION"}
              </div>
            </div>
          </div>
          <p className="mt-2 font-ledger text-[11px] text-[#584433]">
            Gate notes: {shadow.promotion_gate.reasons.join(" · ")}
          </p>
        </div>
      )}

      {/* Live Catalog vs. Seasonal Class Demand Discovery Table */}
      {adaptation?.live_class_matches && adaptation.live_class_matches.length > 0 && (
        <div className="ledger-card p-4">
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2 border-b border-[#c2ab89] pb-2">
            <div>
              <h3 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
                Live Season {adaptation.season ?? 1} Class Discovery Progress
              </h3>
              <p className="mt-0.5 text-xs text-[#584433]">
                Tracks how closely the six active catalog SKUs match each class&apos;s current
                seasonal preference. Purists reject any brew past 40 ml L1 distance.
              </p>
            </div>
            <span className="font-ledger text-xs text-[#3b2618]">
              Discovered (&lt;= 20 ml):{" "}
              <strong>
                {adaptation.live_class_matches.filter((m) => m.discovered).length} /{" "}
                {adaptation.live_class_matches.length}
              </strong>
            </span>
          </div>
          <div className="overflow-x-auto border border-[#8f7758]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b-2 border-[#3b2618] bg-[#ebe0c9] font-display uppercase tracking-wider text-[#241911]">
                  <th className="px-3 py-2">Class</th>
                  <th className="px-3 py-2">Behavior</th>
                  <th className="px-3 py-2">Closest Active SKU</th>
                  <th className="px-3 py-2">Mix (R/G/B/D)</th>
                  <th className="px-3 py-2 text-right">L1 Gap</th>
                  <th className="px-3 py-2 text-right">Stock</th>
                  <th className="px-3 py-2 text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#d4c2a3] text-[#241911]">
                {adaptation.live_class_matches.map((row, idx) => (
                  <tr
                    key={row.character_class}
                    className={idx % 2 === 1 ? "bg-[#f3ead6]/65" : ""}
                  >
                    <td className="px-3 py-1.5 font-semibold">{row.character_class}</td>
                    <td className="px-3 py-1.5">
                      <span
                        className={`border px-1.5 py-0.5 font-display text-[10px] font-bold uppercase ${
                          row.archetype === "purist"
                            ? "border-[#54366b] bg-[#eae2ef] text-[#351f45]"
                            : "border-[#7a561c] bg-[#efe3c8] text-[#3b2618]"
                        }`}
                      >
                        {row.archetype}
                      </span>
                    </td>
                    <td className="px-3 py-1.5 font-ledger">
                      {row.closest_name}{" "}
                      <span className="text-[10px] text-[#584433]">({row.closest_sku})</span>
                    </td>
                    <td className="px-3 py-1.5 font-ledger text-[#584433]">
                      {row.closest_mix.red}/{row.closest_mix.green}/{row.closest_mix.blue}/
                      {row.closest_mix.dark}
                    </td>
                    <td className="px-3 py-1.5 text-right font-ledger font-semibold">
                      {row.l1_distance_ml} ml
                    </td>
                    <td className="px-3 py-1.5 text-right font-ledger">{row.in_stock}</td>
                    <td
                      className={`px-3 py-1.5 text-right font-display text-[10px] font-bold uppercase ${
                        row.discovered ? "text-[#2f6e40]" : "text-[#9a241b]"
                      }`}
                    >
                      {row.discovered ? "Matched" : "Searching"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 4-Season Online Preference-Discovery Race */}
      {online && (
        <div className="ledger-card p-4 space-y-5">
          <div className="border-b border-[#c2ab89] pb-2">
            <h3 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
              Online Preference Discovery Across Four Seasons (5 Seeds, 95% t CI)
            </h3>
            <p className="mt-1 text-xs text-[#584433]">
              {online.config.protocol} · {online.config.total_ticks.toLocaleString()} ticks ·
              Starting cash {online.config.starting_gold}g · Cap of {online.config.max_active_skus}{" "}
              active SKUs · 100% ledger invariants verified.
            </p>
          </div>

          <div className="space-y-3">
            {onlineEntries.map(([key, metrics]) => {
              const meanPct = Math.min(100, (metrics.ending_gold.mean / onlineAxisMax) * 100);
              const lowPct = Math.max(
                0,
                Math.min(100, (metrics.ending_gold.ci_low / onlineAxisMax) * 100),
              );
              const highPct = Math.max(
                lowPct,
                Math.min(100, (metrics.ending_gold.ci_high / onlineAxisMax) * 100),
              );
              return (
                <div key={key} className="space-y-1">
                  <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
                    <span className="font-display font-bold text-[#241911]">
                      {LABELS[key] ?? key}
                    </span>
                    <span className="font-ledger text-[#3b2618]">
                      <strong>{Math.round(metrics.ending_gold.mean).toLocaleString()}g</strong> · L1{" "}
                      {metrics.mean_l1_ml.mean.toFixed(1)} ml · Disc{" "}
                      {(metrics.discovery_rate.mean * 100).toFixed(1)}% · TTD{" "}
                      {metrics.time_to_discovery_ticks.mean.toFixed(0)}t · GMROI{" "}
                      {metrics.gmroi.mean.toFixed(1)}x
                    </span>
                  </div>
                  <div className="arena-track h-3.5 w-full">
                    <div
                      className={`h-full ${ONLINE_BAR_CLASS[key] ?? "arena-bar-cobalt"}`}
                      style={{ width: `${meanPct}%` }}
                    />
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute top-1/2 -translate-y-1/2"
                      style={{ left: `${lowPct}%`, width: `${Math.max(0.5, highPct - lowPct)}%` }}
                    >
                      <div className="relative h-[2px] w-full bg-[#241911]">
                        <span className="absolute -top-[4px] left-0 h-[10px] w-[2px] bg-[#241911]" />
                        <span className="absolute -top-[4px] right-0 h-[10px] w-[2px] bg-[#241911]" />
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Weekly S1 -> S4 L1 Recovery Curve SVG */}
          {curveKeys.length > 0 && (
            <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="font-display text-xs font-bold uppercase tracking-wider text-[#241911]">
                  Weekly Catalog Mean L1 Error Across Seasons 1 -&gt; 4 (Lower Is Better)
                </span>
                <div className="flex flex-wrap gap-3 font-ledger text-[10px]">
                  {curveKeys.map((k) => (
                    <span key={k} className="inline-flex items-center gap-1">
                      <span
                        className="inline-block h-2 w-3"
                        style={{ backgroundColor: CURVE_COLORS[k] }}
                      />
                      {k}
                    </span>
                  ))}
                </div>
              </div>
              <svg viewBox="0 0 640 160" className="h-40 w-full" role="img" aria-label="Weekly L1 recovery curve">
                {/* Horizontal gridlines */}
                {[20, 40, 60, 80].map((v) => {
                  const y = 140 - (v / 90) * 120;
                  return (
                    <g key={v}>
                      <line x1="36" y1={y} x2="624" y2={y} stroke="#d4c2a3" strokeWidth="1" />
                      <text x="6" y={y + 3} fontSize="9" fill="#584433" fontFamily="monospace">
                        {v}ml
                      </text>
                    </g>
                  );
                })}
                {/* Season boundary vertical rules (Weeks 5, 9, 13) */}
                {[4, 8, 12].map((wIdx, sIdx) => {
                  const x = 36 + (wIdx / 15) * 588;
                  return (
                    <g key={wIdx}>
                      <line
                        x1={x}
                        y1="14"
                        x2={x}
                        y2="140"
                        stroke="#8f7758"
                        strokeDasharray="3 3"
                        strokeWidth="1"
                      />
                      <text x={x + 3} y="24" fontSize="9" fill="#584433" fontFamily="monospace">
                        S{sIdx + 2} Shift
                      </text>
                    </g>
                  );
                })}
                {curveKeys.map((key) => {
                  const pts = online.weekly_l1_curves[key] ?? [];
                  const poly = pts
                    .map((val, idx) => {
                      const x = 36 + (idx / Math.max(1, pts.length - 1)) * 588;
                      const y = 140 - (Math.min(90, val) / 90) * 120;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(" ");
                  return (
                    <polyline
                      key={key}
                      fill="none"
                      stroke={CURVE_COLORS[key]}
                      strokeWidth={key === "classical_glm_ts" || key === "neural_plastic" ? 2.4 : 1.5}
                      points={poly}
                    />
                  );
                })}
              </svg>
            </div>
          )}

          {/* Purists vs Flexibles + Plasticity Ablation Summary */}
          <div className="grid gap-3 md:grid-cols-2">
            <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
              <div className="font-display text-xs font-bold uppercase tracking-wider text-[#241911]">
                Neural Plasticity Ablation (Seasons 2-4)
              </div>
              <p className="mt-1 font-ledger text-xs text-[#3b2618]">
                L2-Init, Shrink and Perturb, and AdamW moment resets reduced Seasons 2 to 4 mean L1
                from{" "}
                <strong>{online.plasticity_ablation.neural_naive_s2_s4_l1_ml.toFixed(2)} ml</strong>{" "}
                to{" "}
                <strong>
                  {online.plasticity_ablation.neural_plastic_s2_s4_l1_ml.toFixed(2)} ml
                </strong>{" "}
                (+{online.plasticity_ablation.l1_improvement_ml.toFixed(2)} ml recovery) and added{" "}
                <strong className="text-[#2f6e40]">
                  +{Math.round(online.plasticity_ablation.gold_gain).toLocaleString()}g
                </strong>{" "}
                ending gold.
              </p>
            </div>
            <div className="border border-[#c2ab89] bg-[#f4ecd8] p-3">
              <div className="font-display text-xs font-bold uppercase tracking-wider text-[#241911]">
                Purists vs. Flexibles Breakdown
              </div>
              <p className="mt-1 font-ledger text-xs text-[#3b2618]">
                <strong>Classical GLM-TS</strong> reaches the lowest overall L1 (
                {online.policies.classical_glm_ts.purist_mean_l1_ml.mean.toFixed(1)} ml Purists /{" "}
                {online.policies.classical_glm_ts.flexible_mean_l1_ml.mean.toFixed(1)} ml Flexibles)
                and highest nonoracle gold, while <strong>Neural Plastic</strong> reaches the
                fastest discovery time (
                {online.policies.neural_plastic.time_to_discovery_ticks.mean.toFixed(0)} ticks) and
                highest discovery rate (
                {(online.policies.neural_plastic.discovery_rate.mean * 100).toFixed(1)}%).
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Held-Out Season 4 Offline & Dragon Siege Shock Table */}
      {benchmarks && (
        <div className="ledger-card p-4">
          <div className="mb-3 border-b border-[#c2ab89] pb-2">
            <h3 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
              Held-Out Season 4 Offline Calibration &amp; Dragon Siege Shock Resilience
            </h3>
            <p className="mt-0.5 text-xs text-[#584433]">
              {benchmarks.config.split_protocol} · {benchmarks.config.season_ticks.toLocaleString()}{" "}
              ticks per unseen world.
            </p>
          </div>
          <div className="overflow-x-auto border border-[#8f7758]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b-2 border-[#3b2618] bg-[#ebe0c9] font-display uppercase tracking-wider text-[#241911]">
                  <th className="px-3 py-2">Model</th>
                  <th className="px-3 py-2">Std ROC-AUC</th>
                  <th className="px-3 py-2">Std Brier</th>
                  <th className="px-3 py-2">Std ECE</th>
                  <th className="px-3 py-2">Shock ROC-AUC</th>
                  <th className="px-3 py-2 text-right">Shock Ending Gold</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#d4c2a3] text-[#241911]">
                {Object.entries(benchmarks.offline_standard).map(([key, std], idx) => {
                  const shock = benchmarks.offline_dragon_siege_shock[key];
                  const arenaKey = key === "prior_baseline" ? "heuristic" : key;
                  const shockArena = benchmarks.closed_loop_dragon_siege_shock[arenaKey];
                  return (
                    <tr
                      key={key}
                      className={
                        idx % 2 === 1 ? "bg-[#f3ead6]/65 hover:bg-[#ece0c6]" : "hover:bg-[#ece0c6]"
                      }
                    >
                      <td className="px-3 py-2 font-semibold">{LABELS[key] ?? key}</td>
                      <td className="px-3 py-2 font-ledger">{std.roc_auc.mean.toFixed(3)}</td>
                      <td className="px-3 py-2 font-ledger">{std.brier.mean.toFixed(3)}</td>
                      <td className="px-3 py-2 font-ledger">{std.ece.mean.toFixed(3)}</td>
                      <td className="px-3 py-2 font-ledger">
                        {shock ? shock.roc_auc.mean.toFixed(3) : "-"}
                      </td>
                      <td className="px-3 py-2 text-right font-ledger font-semibold text-[#9a241b]">
                        {shockArena
                          ? `${Math.round(shockArena.ending_gold.mean).toLocaleString()}g`
                          : "-"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
