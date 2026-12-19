import type { LedgerResponse } from "../types";

interface LedgerTabProps {
  ledger: LedgerResponse | null;
}

function entryTypeBadgeClass(entryType: string): string {
  switch (entryType) {
    case "CHECKOUT":
      return "border-[#42663c] bg-[#e7ebd8] text-[#264522]";
    case "BARREL_BUY":
    case "CAPACITY_BUY":
      return "border-[#8f3429] bg-[#f4e2dc] text-[#731c13]";
    case "BREW":
      return "border-[#3c5973] bg-[#e2e9ee] text-[#213b52]";
    default:
      return "border-[#8f6c2e] bg-[#f2e7ca] text-[#593e11]";
  }
}

export function LedgerTab({ ledger }: LedgerTabProps) {
  if (!ledger) {
    return <div className="p-2 text-sm text-[#584433]">Loading accounting ledger...</div>;
  }

  return (
    <section>
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2 border-b border-[#c2ab89] pb-2">
        <div>
          <h3 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
            Immutable General Ledger Journal
          </h3>
          <p className="text-xs text-[#584433]">
            Every gold, liquid ml, and potion balance reconciles against SQLite WAL postings under{" "}
            <code className="font-ledger text-[#7c2d12]">BEGIN IMMEDIATE</code>.
          </p>
        </div>
        <span
          className={`inline-flex items-center gap-1.5 border px-3 py-1 font-display text-xs font-bold uppercase tracking-wide ${
            ledger.invariants.ok
              ? "border-[#42663c] bg-[#e7ebd8] text-[#284723]"
              : "border-[#9a241b] bg-[#f6e0dc] text-[#7a1812]"
          }`}
        >
          <span
            className={`inline-block h-2 w-2 rounded-full ${
              ledger.invariants.ok ? "bg-[#2f6e40]" : "bg-[#9a241b]"
            }`}
          />
          {ledger.invariants.ok
            ? "Balance and Capacity Invariants Verified"
            : "Invariant Violation Detected"}
        </span>
      </div>

      <div className="overflow-x-auto border border-[#8f7758]">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b-2 border-[#3b2618] bg-[#ebe0c9] font-display uppercase tracking-wider text-[#241911]">
              <th className="px-3 py-2">ID</th>
              <th className="px-3 py-2">Tick</th>
              <th className="px-3 py-2">Type</th>
              <th className="px-3 py-2">Description</th>
              <th className="px-3 py-2">Idempotency Key</th>
              <th className="px-3 py-2 text-right">Cash Delta</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#d4c2a3] text-[#241911]">
            {ledger.entries.map((entry, idx) => (
              <tr
                key={entry.id}
                className={idx % 2 === 1 ? "bg-[#f3ead6]/65 hover:bg-[#ece0c6]" : "hover:bg-[#ece0c6]"}
              >
                <td className="px-3 py-2 font-ledger text-[#584433]">#{entry.id}</td>
                <td className="px-3 py-2 font-ledger text-[#584433]">{entry.tick}</td>
                <td className="px-3 py-2">
                  <span
                    className={`border px-2 py-0.5 font-ledger text-[10px] font-semibold ${entryTypeBadgeClass(entry.entry_type)}`}
                  >
                    {entry.entry_type}
                  </span>
                </td>
                <td className="px-3 py-2">{entry.description}</td>
                <td className="px-3 py-2 font-ledger text-[11px] text-[#66523d]">
                  {entry.idempotency_key}
                </td>
                <td
                  className={`px-3 py-2 text-right font-ledger font-semibold ${
                    entry.cash_delta_gold > 0
                      ? "text-[#2a5c36]"
                      : entry.cash_delta_gold < 0
                        ? "text-[#9a241b]"
                        : "text-[#66523d]"
                  }`}
                >
                  {entry.cash_delta_gold > 0
                    ? `+${entry.cash_delta_gold}g`
                    : `${entry.cash_delta_gold}g`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
