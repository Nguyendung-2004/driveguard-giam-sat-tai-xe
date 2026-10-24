import { useMeta } from '../../context/MetaContext'
import { EVENT_STATUS_TONES, LEVEL_TONES } from '../../utils/labels'

export function LevelBadge({ level, compact = false, className = '' }) {
  const { levelLabel } = useMeta()
  const tone = LEVEL_TONES[level]
  if (!tone) return <span className="text-slate">—</span>
  return (
    <span
      className={`inline-flex h-6 items-center rounded-[4px] border-l-[3px] px-2 text-[12px] font-semibold whitespace-nowrap tabular ${tone.bg} ${tone.text} ${tone.border} ${className}`}
    >
      {compact ? `M${level}` : `M${level} · ${levelLabel(level)}`}
    </span>
  )
}

export function StatusBadge({ status, className = '' }) {
  const { statusLabel } = useMeta()
  const tone = EVENT_STATUS_TONES[status] || 'bg-mist text-slate'
  return (
    <span className={`inline-flex h-6 items-center rounded-[4px] px-2 text-[12px] font-medium whitespace-nowrap ${tone} ${className}`}>
      {statusLabel(status)}
    </span>
  )
}

const TONES = {
  neutral: 'bg-mist text-slate',
  info: 'bg-signal-soft text-signal',
  safe: 'bg-safe-soft text-safe',
  amber: 'bg-amber-soft text-amber',
  orange: 'bg-orange-soft text-orange',
  red: 'bg-red-soft text-red'
}

export function Badge({ tone = 'neutral', children, className = '' }) {
  return (
    <span className={`inline-flex h-6 items-center gap-1.5 rounded-[4px] px-2 text-[12px] font-medium whitespace-nowrap ${TONES[tone]} ${className}`}>
      {children}
    </span>
  )
}

export function DeviceStatus({ status, className = '' }) {
  const online = status === 'online'
  return (
    <span className={`inline-flex items-center gap-2 text-[13px] whitespace-nowrap ${online ? 'text-safe' : 'text-slate'} ${className}`}>
      <span className={`h-2 w-2 rounded-full ${online ? 'bg-safe' : 'bg-offline'}`} />
      {online ? 'Trực tuyến' : 'Ngoại tuyến'}
    </span>
  )
}

export function SafetyScore({ value, size = 'md' }) {
  if (value === null || value === undefined) return <span className="text-slate">Chưa có</span>
  const tone = value >= 85 ? 'text-safe' : value >= 70 ? 'text-amber' : value >= 50 ? 'text-orange' : 'text-red'
  const text = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 1 }).format(value)
  return <span className={`font-semibold tabular ${tone} ${size === 'lg' ? 'text-[28px] leading-none' : ''}`}>{text}</span>
}
