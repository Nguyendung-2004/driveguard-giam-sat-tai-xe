export default function Card({ title, subtitle, actions, children, className = '', bodyClassName = 'p-4 sm:p-5', flush = false }) {
  return (
    <section className={`min-w-0 rounded-[8px] border border-line bg-paper ${className}`}>
      {title || actions ? (
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3 sm:px-5">
          <div className="min-w-0">
            {title ? <h2 className="text-[16px] font-semibold text-asphalt">{title}</h2> : null}
            {subtitle ? <p className="text-[12px] text-slate">{subtitle}</p> : null}
          </div>
          {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
        </header>
      ) : null}
      <div className={flush ? '' : bodyClassName}>{children}</div>
    </section>
  )
}

export function KpiCard({ label, value, hint, icon: Icon, tone = 'neutral', onClick }) {
  const toneText = {
    neutral: 'text-asphalt',
    safe: 'text-safe',
    red: 'text-red',
    signal: 'text-signal',
    amber: 'text-amber',
    orange: 'text-orange'
  }[tone]
  const Wrapper = onClick ? 'button' : 'div'
  return (
    <Wrapper
      type={onClick ? 'button' : undefined}
      onClick={onClick}
      className={`flex min-w-0 flex-col rounded-[8px] border border-line bg-paper p-4 text-left sm:p-5 ${onClick ? 'cursor-pointer hover:border-slate' : ''}`}
    >
      <div className="flex items-start justify-between gap-2">
        <span className="group-label min-w-0 leading-4 break-words">{label}</span>
        {Icon ? <Icon size={18} className="shrink-0 text-slate" /> : null}
      </div>
      <span className={`mt-3 text-[28px] leading-none font-semibold tabular ${toneText}`}>{value}</span>
      {hint ? <span className="mt-2 text-[12px] text-slate">{hint}</span> : null}
    </Wrapper>
  )
}

export function PageHeader({ title, description, actions, back }) {
  if (!title && !description && !actions && !back) return null
  return (
    <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
      <div className="min-w-0">
        {back}
        {title ? <h2 className="text-[20px] font-semibold text-asphalt">{title}</h2> : null}
        {description ? <p className="text-[13px] text-slate">{description}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  )
}

export function DetailList({ items, columns = 2 }) {
  return (
    <dl className={`grid grid-cols-1 gap-x-6 gap-y-3 ${columns === 3 ? 'sm:grid-cols-3' : columns === 1 ? '' : 'sm:grid-cols-2'}`}>
      {items.map((item) => (
        <div key={item.label} className="min-w-0">
          <dt className="text-[12px] text-slate">{item.label}</dt>
          <dd className="mt-0.5 text-[14px] break-words text-ink">{item.value ?? '—'}</dd>
        </div>
      ))}
    </dl>
  )
}

export function LoadingBlock({ label = 'Đang tải dữ liệu' }) {
  return (
    <div className="flex items-center justify-center gap-2 py-16 text-[13px] text-slate">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-line border-t-signal" />
      {label}
    </div>
  )
}

export function ErrorBlock({ message, onRetry }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-[8px] border border-line bg-paper px-6 py-14 text-center">
      <p className="text-[14px] font-semibold text-red">Không tải được dữ liệu</p>
      <p className="mt-1 max-w-md text-[13px] text-slate">{message}</p>
      {onRetry ? (
        <button
          type="button"
          onClick={() => onRetry()}
          className="mt-4 h-9 rounded-[6px] border border-line bg-paper px-3.5 text-[14px] font-medium text-ink hover:bg-mist"
        >
          Tải lại
        </button>
      ) : null}
    </div>
  )
}

export function BackLink({ onClick, label }) {
  return (
    <button type="button" onClick={onClick} className="mb-1 inline-flex items-center gap-1 text-[13px] font-medium text-signal hover:underline">
      <span aria-hidden="true">←</span>
      {label}
    </button>
  )
}
