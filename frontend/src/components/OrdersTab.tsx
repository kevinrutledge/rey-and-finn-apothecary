import type { OrderSearchPage } from "../types";

interface OrdersTabProps {
  pageData: OrderSearchPage | null;
  customerFilter: string;
  skuFilter: string;
  sortCol: string;
  sortOrder: string;
  onCustomerFilterChange: (value: string) => void;
  onSkuFilterChange: (value: string) => void;
  onSortColChange: (value: string) => void;
  onSortOrderChange: (value: string) => void;
  onPageChange: (page: number) => void;
}

export function OrdersTab({
  pageData,
  customerFilter,
  skuFilter,
  sortCol,
  sortOrder,
  onCustomerFilterChange,
  onSkuFilterChange,
  onSortColChange,
  onSortOrderChange,
  onPageChange,
}: OrdersTabProps) {
  return (
    <section>
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-3 border-b border-[#c2ab89] pb-2">
        <div>
          <h3 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
            Order Search
          </h3>
          <p className="text-xs text-[#584433]">
            Filter, sort, and paginate completed adventurer line items directly from SQLite.
          </p>
        </div>
        <div className="font-ledger text-xs text-[#3b2618]">
          Matching entries: <strong>{pageData?.total_count ?? 0}</strong>
        </div>
      </div>

      <div className="mb-4 grid gap-2 sm:grid-cols-4">
        <input
          type="text"
          placeholder="Filter by adventurer..."
          value={customerFilter}
          onChange={(e) => onCustomerFilterChange(e.target.value)}
          className="border border-[#584433] bg-[#f6eedc] px-3 py-1.5 font-body text-xs text-[#241911] placeholder:text-[#7a644e]"
        />
        <input
          type="text"
          placeholder="Filter by SKU or potion..."
          value={skuFilter}
          onChange={(e) => onSkuFilterChange(e.target.value)}
          className="border border-[#584433] bg-[#f6eedc] px-3 py-1.5 font-body text-xs text-[#241911] placeholder:text-[#7a644e]"
        />
        <select
          aria-label="Sort column"
          value={sortCol}
          onChange={(e) => onSortColChange(e.target.value)}
          className="ledger-select border border-[#584433] bg-[#f6eedc] px-3 py-1.5 font-display text-xs font-semibold text-[#241911]"
        >
          <option value="timestamp">Sort: Recent</option>
          <option value="line_item_total">Sort: Gold Paid</option>
          <option value="customer_name">Sort: Customer</option>
          <option value="item_sku">Sort: SKU</option>
        </select>
        <select
          aria-label="Sort direction"
          value={sortOrder}
          onChange={(e) => onSortOrderChange(e.target.value)}
          className="ledger-select border border-[#584433] bg-[#f6eedc] px-3 py-1.5 font-display text-xs font-semibold text-[#241911]"
        >
          <option value="desc">Descending</option>
          <option value="asc">Ascending</option>
        </select>
      </div>

      <div className="overflow-x-auto border border-[#8f7758]">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b-2 border-[#3b2618] bg-[#ebe0c9] font-display uppercase tracking-wider text-[#241911]">
              <th className="px-3 py-2">Tick</th>
              <th className="px-3 py-2">Patron</th>
              <th className="px-3 py-2">Class</th>
              <th className="px-3 py-2">Formula</th>
              <th className="px-3 py-2 text-right">Gold</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#d4c2a3] text-[#241911]">
            {pageData && pageData.results.length > 0 ? (
              pageData.results.map((row, idx) => (
                <tr
                  key={row.line_item_id}
                  className={idx % 2 === 1 ? "bg-[#f3ead6]/65 hover:bg-[#ece0c6]" : "hover:bg-[#ece0c6]"}
                >
                  <td className="px-3 py-2 font-ledger text-[#584433]">#{row.tick}</td>
                  <td className="px-3 py-2 font-semibold">{row.customer_name}</td>
                  <td className="px-3 py-2 text-[#724720]">{row.character_class}</td>
                  <td className="px-3 py-2">{row.item_sku}</td>
                  <td className="px-3 py-2 text-right font-ledger font-semibold text-[#2a5c36]">
                    {row.line_item_total}g
                  </td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={5} className="px-3 py-6 text-center italic text-[#66523d]">
                  No orders yet. Advance ticks to welcome visiting adventurers.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <div className="mt-4 flex items-center justify-end gap-2 text-xs">
        <button
          type="button"
          disabled={!pageData?.previous}
          onClick={() => pageData?.previous && onPageChange(Number(pageData.previous))}
          className="btn-parchment px-3 py-1 font-display font-semibold uppercase tracking-wide disabled:opacity-40"
        >
          Previous
        </button>
        <button
          type="button"
          disabled={!pageData?.next}
          onClick={() => pageData?.next && onPageChange(Number(pageData.next))}
          className="btn-parchment px-3 py-1 font-display font-semibold uppercase tracking-wide disabled:opacity-40"
        >
          Next
        </button>
      </div>
    </section>
  );
}
