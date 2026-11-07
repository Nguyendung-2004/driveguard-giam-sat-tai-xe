import { ChevronLeft, ChevronRight } from 'lucide-react'
import { formatNumber } from '../../utils/format'

function pageList(current, totalPages) {
  if (totalPages <= 7) return Array.from({ length: totalPages }, (_, i) => i + 1)
  const pages = new Set([1, totalPages, current, current - 1, current + 1])
  if (current <= 3) [2, 3, 4].forEach((p) => pages.add(p))
  if (current >= totalPages - 2) [totalPages - 3, totalPages - 2, totalPages - 1].forEach((p) => pages.add(p))
  const sorted = [...pages].filter((p) => p >= 1 && p <= totalPages).sort((a, b) => a - b)
  const result = []
  sorted.forEach((p, i) => {
    if (i > 0 && p - sorted[i - 1] > 1) result.push(`gap-${p}`)
    result.push(p)
  })
  return result
}

export default function Pagination({ page, size, total, onChange }) {
  const totalPages = Math.max(1, Math.ceil((total || 0) / (size || 20)))
  const from = total ? (page - 1) * size + 1 : 0
  const to = Math.min(total || 0, page * size)
  const buttonClass =
    'flex h-8 min-w-8 items-center justify-center rounded-[6px] border px-2 text-[13px] tabular disabled:cursor-not-allowed disabled:opacity-45'
  return (
    <div className="flex flex-col gap-3 border-t border-line px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
      <p className="text-[13px] text-slate tabular">
        Hiển thị {formatNumber(from, 0)}–{formatNumber(to, 0)} trong {formatNumber(total || 0, 0)} bản ghi
      </p>
      <div className="flex flex-wrap items-center gap-1">
        <button
          type="button"
          className={`${buttonClass} border-line bg-paper text-ink hover:bg-mist`}
          disabled={page <= 1}
          onClick={() => onChange(page - 1)}
          aria-label="Trang trước"
        >
          <ChevronLeft size={16} />
        </button>
        {pageList(page, totalPages).map((item) =>
          typeof item === 'string' ? (
            <span key={item} className="px-1 text-slate">
              …
            </span>
          ) : (
            <button
              key={item}
              type="button"
              onClick={() => onChange(item)}
              className={`${buttonClass} ${item === page ? 'border-signal bg-signal-soft font-semibold text-signal' : 'border-line bg-paper text-ink hover:bg-mist'}`}
            >
              {item}
            </button>
          )
        )}
        <button
          type="button"
          className={`${buttonClass} border-line bg-paper text-ink hover:bg-mist`}
          disabled={page >= totalPages}
          onClick={() => onChange(page + 1)}
          aria-label="Trang sau"
        >
          <ChevronRight size={16} />
        </button>
      </div>
    </div>
  )
}
