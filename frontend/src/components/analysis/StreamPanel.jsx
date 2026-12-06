import { useMeta } from '../../context/MetaContext'
import { formatNumber, formatPercent } from '../../utils/format'
import { LEVEL_TONES, STATE_BORDER } from '../../utils/labels'
import EventTypeIcon from '../ui/EventTypeIcon'
import LevelBadge from '../ui/LevelBadge'

export const PROBABILITY_LABELS = {
  eye_closed: 'Mắt nhắm',
  yawn: 'Ngáp',
  phone_usage: 'Điện thoại',
  smoking: 'Thuốc lá',
  drinking: 'Đồ uống'
}

const OBJECT_LABELS = { phone: 'Điện thoại', cigarette: 'Thuốc lá', drink: 'Đồ uống' }

let audioContext = null

export function playAlertTone(level) {
  try {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext
    if (!AudioContextClass) return
    if (!audioContext) audioContext = new AudioContextClass()
    const frequency = { 1: 660, 2: 880, 3: 1100 }[level] || 660
    const repeats = level >= 3 ? 3 : level === 2 ? 2 : 1
    for (let index = 0; index < repeats; index += 1) {
      const start = audioContext.currentTime + index * 0.22
      const oscillator = audioContext.createOscillator()
      const gain = audioContext.createGain()
      oscillator.frequency.value = frequency
      gain.gain.setValueAtTime(0.0001, start)
      gain.gain.exponentialRampToValueAtTime(0.18, start + 0.02)
      gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.16)
      oscillator.connect(gain).connect(audioContext.destination)
      oscillator.start(start)
      oscillator.stop(start + 0.18)
    }
  } catch {
    return
  }
}

export function objectLabel(name) {
  return OBJECT_LABELS[name] || name
}

export function formatClock(seconds) {
  if (seconds === null || seconds === undefined) return '—'
  const total = Math.max(0, Number(seconds))
  const minutes = Math.floor(total / 60)
  const rest = total - minutes * 60
  return `${String(minutes).padStart(2, '0')}:${rest.toFixed(1).padStart(4, '0')}`
}

export function ProbabilityBar({ label, value, threshold }) {
  const ratio = Math.max(0, Math.min(1, Number(value) || 0))
  const over = threshold !== null && threshold !== undefined && ratio >= threshold
  return (
    <div className="min-w-0">
      <div className="flex items-center justify-between gap-2 text-[12px]">
        <span className="truncate text-slate">{label}</span>
        <span className={`tabular font-semibold ${over ? 'text-red' : 'text-ink'}`}>{formatNumber(value, 2)}</span>
      </div>
      <div className="relative mt-1 h-1.5 rounded-[3px] bg-line">
        <div className={`h-1.5 rounded-[3px] ${over ? 'bg-red' : 'bg-signal'}`} style={{ width: `${ratio * 100}%` }} />
        {threshold !== null && threshold !== undefined ? (
          <span className="absolute -top-1 h-3.5 w-0.5 bg-ink" style={{ left: `${Math.min(1, threshold) * 100}%` }} aria-hidden="true" />
        ) : null}
      </div>
    </div>
  )
}

export function StateBanner({ state, calibrating, fps, latency }) {
  const { stateLabel } = useMeta()
  const tone = {
    level1: 'text-amber',
    level2: 'text-orange',
    level3: 'text-red',
    normal: 'text-safe'
  }[state] || 'text-slate'
  return (
    <div className={`flex flex-wrap items-center justify-between gap-3 rounded-[8px] border border-line border-l-4 bg-paper px-4 py-3 ${STATE_BORDER[state] || 'border-l-slate'}`}>
      <div className="min-w-0">
        <p className="text-[12px] text-slate">Trạng thái</p>
        <p className={`text-[18px] font-semibold ${tone}`}>{state ? stateLabel(state) : 'Chưa bắt đầu'}</p>
        {calibrating ? <p className="text-[12px] text-slate">Đang hiệu chỉnh tư thế đầu, hãy nhìn thẳng về phía trước</p> : null}
      </div>
      <dl className="flex gap-5 text-right">
        <div>
          <dt className="text-[12px] text-slate">Khung/giây</dt>
          <dd className="tabular text-[16px] font-semibold text-ink">{formatNumber(fps, 1)}</dd>
        </div>
        <div>
          <dt className="text-[12px] text-slate">Xử lý mỗi khung</dt>
          <dd className="tabular text-[16px] font-semibold text-ink">{latency === null || latency === undefined ? '—' : `${formatNumber(latency, 0)} ms`}</dd>
        </div>
      </dl>
    </div>
  )
}

export function MetricsGrid({ telemetry, yawnCount }) {
  const items = [
    ['EAR', formatNumber(telemetry?.ear, 3)],
    ['MAR', formatNumber(telemetry?.mar, 3)],
    ['Yaw', telemetry?.yaw === null || telemetry?.yaw === undefined ? '—' : `${formatNumber(telemetry.yaw, 1)}°`],
    ['Pitch', telemetry?.pitch === null || telemetry?.pitch === undefined ? '—' : `${formatNumber(telemetry.pitch, 1)}°`],
    ['PERCLOS', formatPercent(telemetry?.perclos, 1)],
    ['Số lần ngáp', yawnCount ?? '—']
  ]
  return (
    <dl className="grid grid-cols-3 gap-px overflow-hidden rounded-[8px] border border-line bg-line">
      {items.map(([label, value]) => (
        <div key={label} className="bg-paper px-3 py-2">
          <dt className="text-[12px] text-slate">{label}</dt>
          <dd className="tabular text-[15px] font-semibold text-ink">{value}</dd>
        </div>
      ))}
    </dl>
  )
}

export function ActiveAlerts({ alerts }) {
  const { eventLabel } = useMeta()
  if (!alerts?.length) return <p className="text-[13px] text-slate">Không có cảnh báo đang bật</p>
  return (
    <ul className="flex flex-col gap-1.5">
      {alerts.map((alert) => (
        <li key={`${alert.event_type}-${alert.level}`} className={`flex items-center justify-between gap-2 rounded-[6px] border-l-[3px] px-3 py-2 ${LEVEL_TONES[alert.level]?.bg} ${LEVEL_TONES[alert.level]?.border}`}>
          <span className="inline-flex min-w-0 items-center gap-2 text-[13px] font-medium text-ink">
            <EventTypeIcon type={alert.event_type} level={alert.level} />
            <span className="truncate">{eventLabel(alert.event_type)}</span>
          </span>
          <LevelBadge level={alert.level} compact />
        </li>
      ))}
    </ul>
  )
}

export function EventList({ events, emptyText = 'Chưa có sự kiện nào được xác nhận' }) {
  const { eventLabel } = useMeta()
  if (!events?.length) return <p className="text-[13px] text-slate">{emptyText}</p>
  return (
    <ul className="flex flex-col divide-y divide-line">
      {events.map((event, index) => (
        <li key={`${event.event_type}-${event.started_at}-${event.level}-${index}`} className="flex gap-3 py-2.5">
          {event.snapshot ? (
            <img src={event.snapshot} alt={`Khung minh chứng ${eventLabel(event.event_type)}`} className="h-16 w-24 shrink-0 rounded-[6px] border border-line object-cover" />
          ) : null}
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex min-w-0 items-center gap-1.5 text-[13px] font-semibold text-ink">
                <EventTypeIcon type={event.event_type} level={event.level} />
                <span className="truncate">{eventLabel(event.event_type)}</span>
              </span>
              <LevelBadge level={event.level} compact />
            </div>
            <p className="mt-0.5 text-[12px] text-slate tabular">
              Bắt đầu {formatClock(event.started_at)} · kéo dài {formatNumber(event.duration_seconds, 1)} giây · tin cậy {formatNumber(event.confidence, 2)}
            </p>
          </div>
        </li>
      ))}
    </ul>
  )
}

export function DetectionList({ detections }) {
  if (!detections?.length) return <p className="text-[13px] text-slate">Không phát hiện điện thoại, thuốc lá hay đồ uống</p>
  return (
    <ul className="flex flex-wrap gap-1.5">
      {detections.map((detection, index) => (
        <li key={`${detection.class_name}-${index}`} className="rounded-[6px] border border-line bg-mist px-2 py-1 text-[12px] text-ink tabular">
          {objectLabel(detection.class_name)} {formatNumber(detection.confidence, 2)}
          {detection.oversize ? <span className="text-slate"> · bỏ qua (quá lớn so với mặt)</span> : null}
        </li>
      ))}
    </ul>
  )
}

export function SectionTitle({ children }) {
  return <h3 className="mb-2 text-[12px] font-semibold tracking-[0.04em] text-slate uppercase">{children}</h3>
}

export function StreamDetails({ frame, events }) {
  return (
    <div className="flex flex-col gap-4">
      <StateBanner state={frame?.telemetry?.state} calibrating={frame?.calibrating} fps={frame?.fps} latency={frame?.latency_ms} />
      <div>
        <SectionTitle>Cảnh báo đang bật</SectionTitle>
        <ActiveAlerts alerts={frame?.telemetry?.active_alerts} />
      </div>
      <div>
        <SectionTitle>Chỉ số khuôn mặt</SectionTitle>
        <MetricsGrid telemetry={frame?.telemetry} yawnCount={frame?.yawn_count} />
      </div>
      <div>
        <SectionTitle>Xác suất mô hình</SectionTitle>
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
          {Object.entries(PROBABILITY_LABELS).map(([key, label]) => (
            <ProbabilityBar key={key} label={label} value={frame?.probabilities?.[key]} />
          ))}
        </div>
      </div>
      <div>
        <SectionTitle>Sự kiện đã xác nhận ({events.length})</SectionTitle>
        <div className="max-h-[360px] overflow-y-auto">
          <EventList events={[...events].reverse()} />
        </div>
      </div>
    </div>
  )
}
