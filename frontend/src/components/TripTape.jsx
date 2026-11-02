import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useMeta } from '../context/MetaContext'
import { LEVEL_TONES } from '../utils/labels'
import { formatDateTime, formatShortDate, parseDateTime } from '../utils/format'
import EventTypeIcon from './ui/EventTypeIcon'

const MINUTE = 60000
const HOUR = 60 * MINUTE

const LEVEL_HEIGHT = { 1: '45%', 2: '70%', 3: '100%' }
const MARKER_MIN_GAP_PX = 6
const LABEL_FACTORS = [1, 2, 3, 4, 6, 8, 12]

function pickScale(spanMs) {
  if (spanMs <= 2 * HOUR) return { tick: 15 * MINUTE, label: 30 * MINUTE, format: 'time' }
  if (spanMs <= 8 * HOUR) return { tick: HOUR, label: HOUR, format: 'time' }
  if (spanMs <= 36 * HOUR) return { tick: HOUR, label: 3 * HOUR, format: 'time' }
  return { tick: 6 * HOUR, label: 24 * HOUR, format: 'date' }
}

function alignedMarks(startMs, endMs, step) {
  const origin = new Date(startMs)
  origin.setHours(0, 0, 0, 0)
  const originMs = origin.getTime()
  const marks = []
  let k = Math.ceil((startMs - originMs) / step)
  let t = originMs + k * step
  while (t <= endMs && marks.length < 500) {
    marks.push(t)
    k += 1
    t = originMs + k * step
  }
  return marks
}

function labelText(ms, format) {
  const d = new Date(ms)
  if (format === 'date') return formatShortDate(d)
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

export default function TripTape({
  start,
  end,
  events = [],
  segments = [],
  onEventClick,
  eventHref = (event) => `/su-kien/${event.id}`,
  showLabels = true,
  ariaLabel = 'Băng hành trình'
}) {
  const navigate = useNavigate()
  const { eventLabel, levelLabel } = useMeta()
  const [hovered, setHovered] = useState(null)
  const [width, setWidth] = useState(0)
  const stripRef = useRef(null)

  useEffect(() => {
    const element = stripRef.current
    if (!element) return undefined
    const update = () => setWidth(element.clientWidth)
    update()
    if (typeof ResizeObserver === 'undefined') return undefined
    const observer = new ResizeObserver(update)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  const startMs = parseDateTime(start)?.getTime() ?? Date.now() - 24 * HOUR
  const rawEnd = parseDateTime(end)?.getTime() ?? Date.now()
  const endMs = Math.max(rawEnd, startMs + MINUTE)
  const span = endMs - startMs

  const position = (ms) => Math.min(100, Math.max(0, ((ms - startMs) / span) * 100))

  const scale = useMemo(() => pickScale(span), [span])
  const ticks = useMemo(() => alignedMarks(startMs, endMs, scale.tick), [startMs, endMs, scale.tick])

  const labels = useMemo(() => {
    let step = scale.label
    if (width > 0) {
      const minGap = scale.format === 'date' ? 42 : 46
      for (const factor of LABEL_FACTORS) {
        step = scale.label * factor
        if ((width * step) / span >= minGap) break
      }
    }
    const marks = alignedMarks(startMs, endMs, step)
    if (marks.length < 2) return rawEnd > startMs + MINUTE ? [startMs, endMs] : [startMs]
    return marks
  }, [startMs, endMs, rawEnd, span, scale, width])

  const placedSegments = useMemo(
    () =>
      segments
        .map((segment) => {
          const s = parseDateTime(segment.start)?.getTime()
          const e = parseDateTime(segment.end)?.getTime() ?? endMs
          if (s === undefined || e < startMs || s > endMs) return null
          const left = position(Math.max(s, startMs))
          const right = position(Math.min(e, endMs))
          return { left, width: Math.max(0.4, right - left) }
        })
        .filter(Boolean),
    [segments, startMs, endMs]
  )

  const placedEvents = useMemo(() => {
    const placed = events
      .map((event) => {
        const t = parseDateTime(event.started_at)?.getTime()
        if (t === undefined || t < startMs || t > endMs) return null
        return { event, left: position(t) }
      })
      .filter(Boolean)
      .sort((a, b) => a.left - b.left || a.event.level - b.event.level)
    if (width > 0) {
      let previousPx = -Infinity
      for (const item of placed) {
        const px = Math.min(width, Math.max((item.left / 100) * width, previousPx + MARKER_MIN_GAP_PX))
        item.left = (px / width) * 100
        previousPx = px
      }
    }
    return placed.sort((a, b) => a.event.level - b.event.level)
  }, [events, startMs, endMs, width])

  const openEvent = (event) => {
    if (onEventClick) onEventClick(event)
    else if (eventHref) navigate(eventHref(event))
  }

  const tooltipAlign = hovered ? (hovered.left < 14 ? 'start' : hovered.left > 86 ? 'end' : 'center') : 'center'

  return (
    <div className="relative w-full min-w-0 select-none" aria-label={ariaLabel}>
      {hovered ? (
        <div
          className="pointer-events-none absolute bottom-full z-20 mb-2 w-max max-w-[240px] rounded-[6px] border border-line bg-paper px-2.5 py-2 text-[12px]"
          style={{
            left: `${hovered.left}%`,
            transform: tooltipAlign === 'center' ? 'translateX(-50%)' : tooltipAlign === 'end' ? 'translateX(-100%)' : 'none'
          }}
        >
          <div className="flex items-center gap-1.5 font-semibold text-asphalt">
            <EventTypeIcon type={hovered.event.event_type} level={hovered.event.level} size={14} />
            {eventLabel(hovered.event.event_type)}
          </div>
          <div className="mt-1 flex items-center gap-2 text-slate tabular">
            <span className={`font-semibold ${LEVEL_TONES[hovered.event.level]?.text || ''}`}>
              M{hovered.event.level} · {levelLabel(hovered.event.level)}
            </span>
            <span>{formatDateTime(hovered.event.started_at, true)}</span>
          </div>
        </div>
      ) : null}

      <div ref={stripRef} className="relative h-[28px] w-full overflow-hidden rounded-[6px] border border-line bg-mist" data-testid="trip-tape">
        {placedSegments.map((segment, index) => (
          <div
            key={`seg-${index}`}
            className="absolute top-0 bottom-0 bg-paper"
            style={{ left: `${segment.left}%`, width: `${segment.width}%` }}
          />
        ))}
        {ticks.map((tick) => (
          <div key={`tick-${tick}`} className="absolute top-0 bottom-0 w-px bg-line" style={{ left: `${position(tick)}%` }} />
        ))}
        {placedEvents.map(({ event, left }) => {
          const tone = LEVEL_TONES[event.level] || LEVEL_TONES[1]
          return (
            <button
              key={`ev-${event.id}`}
              type="button"
              aria-label={`${eventLabel(event.event_type)}, mức ${event.level}, ${formatDateTime(event.started_at)}`}
              className="group absolute top-0 bottom-0 flex w-[9px] -translate-x-1/2 cursor-pointer items-end justify-center focus-visible:outline-offset-0"
              style={{ left: `${left}%` }}
              onMouseEnter={() => setHovered({ event, left })}
              onMouseLeave={() => setHovered(null)}
              onFocus={() => setHovered({ event, left })}
              onBlur={() => setHovered(null)}
              onClick={() => openEvent(event)}
            >
              <span className={`block w-[3px] ${tone.fill} group-hover:w-[5px]`} style={{ height: LEVEL_HEIGHT[event.level] || '45%' }} />
            </button>
          )
        })}
      </div>

      {showLabels ? (
        <div className="relative mt-1 h-4 w-full overflow-hidden">
          {labels.map((mark) => {
            const left = position(mark)
            const px = (left / 100) * width
            const align = px < 18 ? 'none' : width - px < 18 ? 'translateX(-100%)' : 'translateX(-50%)'
            return (
              <span
                key={`label-${mark}`}
                className="absolute top-0 text-[11px] leading-4 whitespace-nowrap text-slate tabular"
                style={{ left: `${left}%`, transform: align }}
              >
                {labelText(mark, scale.format)}
              </span>
            )
          })}
        </div>
      ) : null}
    </div>
  )
}

export function TapeLegend() {
  const { levelLabel } = useMeta()
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-slate">
      {[1, 2, 3].map((level) => (
        <span key={level} className="inline-flex items-center gap-1.5">
          <span className={`inline-block w-[3px] ${LEVEL_TONES[level].fill}`} style={{ height: level === 3 ? 14 : level === 2 ? 10 : 7 }} />
          M{level} · {levelLabel(level)}
        </span>
      ))}
      <span className="inline-flex items-center gap-1.5">
        <span className="inline-block h-3 w-4 rounded-[2px] border border-line bg-paper" />
        Đang có hành trình
      </span>
    </div>
  )
}
