import { LoaderCircle } from 'lucide-react'
import EmptyState from './EmptyState'

export default function Table({
  columns,
  rows,
  rowKey = 'id',
  loading = false,
  error,
  emptyTitle = 'Chưa có dữ liệu',
  emptyDescription,
  emptyAction,
  onRowClick,
  minWidth = 760,
  rowClassName
}) {
  const hasRows = Array.isArray(rows) && rows.length > 0
  return (
    <div className="relative">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-[13px]" style={{ minWidth }}>
          <thead>
            <tr className="bg-mist">
              {columns.map((column) => (
                <th
                  key={column.key}
                  scope="col"
                  className={`h-10 border-b border-line px-3 text-[12px] first:pl-4 last:pr-4 font-semibold whitespace-nowrap text-slate ${column.align === 'right' ? 'text-right' : column.align === 'center' ? 'text-center' : ''} ${column.headerClassName || ''}`}
                  style={column.width ? { width: column.width } : undefined}
                >
                  {column.title}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {hasRows
              ? rows.map((row, index) => (
                  <tr
                    key={typeof rowKey === 'function' ? rowKey(row, index) : row[rowKey]}
                    onClick={onRowClick ? () => onRowClick(row) : undefined}
                    className={`h-11 border-b border-line last:border-b-0 hover:bg-mist ${onRowClick ? 'cursor-pointer' : ''} ${rowClassName ? rowClassName(row) : ''}`}
                  >
                    {columns.map((column) => (
                      <td
                        key={column.key}
                        className={`px-3 py-2 align-middle first:pl-4 last:pr-4 text-ink ${column.align === 'right' ? 'text-right' : column.align === 'center' ? 'text-center' : ''} ${column.className || ''}`}
                      >
                        {column.render ? column.render(row, index) : row[column.key] ?? '—'}
                      </td>
                    ))}
                  </tr>
                ))
              : null}
          </tbody>
        </table>
      </div>
      {!hasRows && !loading ? (
        error ? (
          <EmptyState tone="error" title="Không tải được dữ liệu" description={error} />
        ) : (
          <EmptyState title={emptyTitle} description={emptyDescription} action={emptyAction} />
        )
      ) : null}
      {loading ? (
        <div className={`flex items-center justify-center gap-2 text-[13px] text-slate ${hasRows ? 'absolute inset-0 bg-paper/60' : 'py-14'}`}>
          <LoaderCircle size={16} className="animate-spin" />
          Đang tải dữ liệu
        </div>
      ) : null}
    </div>
  )
}
