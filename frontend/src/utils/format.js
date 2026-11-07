const numberFormatters = new Map()

function numberFormatter(digits) {
  const key = String(digits)
  if (!numberFormatters.has(key)) {
    numberFormatters.set(
      key,
      new Intl.NumberFormat('vi-VN', { minimumFractionDigits: 0, maximumFractionDigits: digits })
    )
  }
  return numberFormatters.get(key)
}

export function parseDateTime(value) {
  if (!value) return null
  if (value instanceof Date) return value
  const text = String(value)
  if (/^\d{4}-\d{2}-\d{2}$/.test(text)) {
    const [y, m, d] = text.split('-').map(Number)
    return new Date(y, m - 1, d)
  }
  const match = text.match(/^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?/)
  if (match) {
    const [, y, mo, d, h, mi, s, ms] = match
    return new Date(Number(y), Number(mo) - 1, Number(d), Number(h), Number(mi), Number(s || 0), Number((ms || '0').slice(0, 3).padEnd(3, '0')))
  }
  const parsed = new Date(text)
  return Number.isNaN(parsed.getTime()) ? null : parsed
}

const pad = (n) => String(n).padStart(2, '0')

export function formatDate(value) {
  const d = parseDateTime(value)
  if (!d) return '—'
  return `${pad(d.getDate())}/${pad(d.getMonth() + 1)}/${d.getFullYear()}`
}

export function formatTime(value, withSeconds = false) {
  const d = parseDateTime(value)
  if (!d) return '—'
  const base = `${pad(d.getHours())}:${pad(d.getMinutes())}`
  return withSeconds ? `${base}:${pad(d.getSeconds())}` : base
}

export function formatDateTime(value, withSeconds = false) {
  const d = parseDateTime(value)
  if (!d) return '—'
  return `${formatTime(d, withSeconds)} ${formatDate(d)}`
}

export function formatShortDate(value) {
  const d = parseDateTime(value)
  if (!d) return ''
  return `${pad(d.getDate())}/${pad(d.getMonth() + 1)}`
}

export function toIsoDate(date) {
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
}

export function formatNumber(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return numberFormatter(digits).format(Number(value))
}

export function formatPercent(ratio, digits = 0) {
  if (ratio === null || ratio === undefined) return '—'
  return `${formatNumber(Number(ratio) * 100, digits)}%`
}

export function formatSeconds(value) {
  if (value === null || value === undefined) return '—'
  return `${formatNumber(value, 1)} giây`
}

export function formatMinutes(totalMinutes) {
  if (totalMinutes === null || totalMinutes === undefined) return '—'
  const minutes = Math.max(0, Math.round(Number(totalMinutes)))
  const hours = Math.floor(minutes / 60)
  const rest = minutes % 60
  if (hours === 0) return `${rest} phút`
  if (rest === 0) return `${hours} giờ`
  return `${hours} giờ ${rest} phút`
}

export function formatHours(value) {
  if (value === null || value === undefined) return '—'
  return `${formatNumber(value, 1)} giờ`
}

export function formatRelative(value, now = new Date()) {
  const d = parseDateTime(value)
  if (!d) return '—'
  const diff = Math.round((now.getTime() - d.getTime()) / 1000)
  if (diff < 5) return 'vừa xong'
  if (diff < 60) return `${diff} giây trước`
  if (diff < 3600) return `${Math.floor(diff / 60)} phút trước`
  if (diff < 86400) return `${Math.floor(diff / 3600)} giờ trước`
  return formatDateTime(d)
}
