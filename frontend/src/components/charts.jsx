import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useMeta } from '../context/MetaContext'
import { CHART_COLORS } from '../utils/labels'
import { formatNumber, formatShortDate } from '../utils/format'
import EmptyState from './ui/EmptyState'

const AXIS_TICK = { fill: CHART_COLORS.slate, fontSize: 12, fontFamily: 'Be Vietnam Pro, sans-serif' }
const ANIMATION = { isAnimationActive: false }
const LEVEL_COLORS = { level1: CHART_COLORS.amber, level2: CHART_COLORS.orange, level3: CHART_COLORS.red }

function ChartTooltip({ active, payload, label, labelFormatter }) {
  if (!active || !payload || !payload.length) return null
  const total = payload.reduce((sum, item) => sum + (Number(item.value) || 0), 0)
  return (
    <div className="rounded-[6px] border border-line bg-paper px-2.5 py-2 text-[12px]">
      <p className="mb-1 font-semibold text-asphalt">{labelFormatter ? labelFormatter(label, payload) : label}</p>
      {payload.map((item) => (
        <p key={item.dataKey} className="flex items-center gap-2 text-ink tabular">
          <span className="inline-block h-2 w-2 rounded-[2px]" style={{ background: item.color || item.fill }} />
          <span className="text-slate">{item.name}</span>
          <span className="ml-auto pl-3 font-semibold">{formatNumber(item.value, 0)}</span>
        </p>
      ))}
      {payload.length > 1 ? (
        <p className="mt-1 flex border-t border-line pt-1 text-ink tabular">
          <span className="text-slate">Tổng</span>
          <span className="ml-auto pl-3 font-semibold">{formatNumber(total, 0)}</span>
        </p>
      ) : null}
    </div>
  )
}

export function LevelLegend() {
  const { levelLabel } = useMeta()
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-slate">
      {[1, 2, 3].map((level) => (
        <span key={level} className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-[2px]" style={{ background: LEVEL_COLORS[`level${level}`] }} />
          M{level} · {levelLabel(level)}
        </span>
      ))}
    </div>
  )
}

function hasValues(data, keys) {
  return Array.isArray(data) && data.some((row) => keys.some((key) => Number(row[key]) > 0))
}

function ChartEmpty({ height, text = 'Chưa có sự kiện nào trong khoảng thời gian này.' }) {
  return (
    <div style={{ height }} className="flex items-center justify-center">
      <EmptyState compact title={text} />
    </div>
  )
}

export function LevelStackedChart({ data, xKey = 'date', xFormatter = formatShortDate, labelFormatter, height = 260 }) {
  const { levelLabel } = useMeta()
  if (!hasValues(data, ['level1', 'level2', 'level3', 'count'])) return <ChartEmpty height={height} />
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 0 }} barCategoryGap="22%">
          <CartesianGrid stroke={CHART_COLORS.grid} strokeDasharray="4 4" vertical={false} />
          <XAxis dataKey={xKey} tickFormatter={xFormatter} tick={AXIS_TICK} axisLine={{ stroke: CHART_COLORS.grid }} tickLine={false} interval="preserveStartEnd" minTickGap={8} />
          <YAxis allowDecimals={false} tick={AXIS_TICK} axisLine={false} tickLine={false} width={48} />
          <Tooltip
            cursor={{ fill: CHART_COLORS.mist }}
            content={<ChartTooltip labelFormatter={labelFormatter || ((value) => xFormatter(value))} />}
          />
          <Bar dataKey="level1" name={`M1 · ${levelLabel(1)}`} stackId="level" fill={LEVEL_COLORS.level1} {...ANIMATION} />
          <Bar dataKey="level2" name={`M2 · ${levelLabel(2)}`} stackId="level" fill={LEVEL_COLORS.level2} {...ANIMATION} />
          <Bar dataKey="level3" name={`M3 · ${levelLabel(3)}`} stackId="level" fill={LEVEL_COLORS.level3} radius={[3, 3, 0, 0]} {...ANIMATION} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function TypeBarChart({ data, height = 280, color = CHART_COLORS.signal }) {
  const { eventLabel } = useMeta()
  if (!hasValues(data, ['count'])) return <ChartEmpty height={height} />
  const rows = (data || []).map((row) => ({ ...row, name: eventLabel(row.event_type) || row.label }))
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, left: 0, bottom: 0 }} barCategoryGap="28%">
          <CartesianGrid stroke={CHART_COLORS.grid} strokeDasharray="4 4" horizontal={false} />
          <XAxis type="number" allowDecimals={false} tick={AXIS_TICK} axisLine={false} tickLine={false} />
          <YAxis type="category" dataKey="name" tick={{ ...AXIS_TICK, fill: CHART_COLORS.ink }} axisLine={false} tickLine={false} width={168} />
          <Tooltip cursor={{ fill: CHART_COLORS.mist }} content={<ChartTooltip />} />
          <Bar dataKey="count" name="Số sự kiện" fill={color} radius={[0, 3, 3, 0]} {...ANIMATION} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function HourChart({ data, height = 240 }) {
  const stacked = Array.isArray(data) && data.some((row) => row.level1 !== undefined)
  if (!hasValues(data, ['count', 'level1', 'level2', 'level3'])) return <ChartEmpty height={height} />
  const hourLabel = (hour) => `${String(hour).padStart(2, '0')}h`
  const tooltipLabel = (hour) => `${String(hour).padStart(2, '0')}:00 – ${String(hour).padStart(2, '0')}:59`
  if (stacked) {
    return <LevelStackedChart data={data} xKey="hour" xFormatter={hourLabel} labelFormatter={tooltipLabel} height={height} />
  }
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 0 }} barCategoryGap="18%">
          <CartesianGrid stroke={CHART_COLORS.grid} strokeDasharray="4 4" vertical={false} />
          <XAxis dataKey="hour" tickFormatter={hourLabel} tick={AXIS_TICK} axisLine={{ stroke: CHART_COLORS.grid }} tickLine={false} interval="preserveStartEnd" minTickGap={6} />
          <YAxis allowDecimals={false} tick={AXIS_TICK} axisLine={false} tickLine={false} width={48} />
          <Tooltip cursor={{ fill: CHART_COLORS.mist }} content={<ChartTooltip labelFormatter={tooltipLabel} />} />
          <Bar dataKey="count" name="Số sự kiện" fill={CHART_COLORS.signal} radius={[3, 3, 0, 0]} {...ANIMATION} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function SimpleBarChart({ data, xKey, xFormatter, yKey = 'count', name = 'Số sự kiện', height = 240, color = CHART_COLORS.signal }) {
  if (!hasValues(data, [yKey])) return <ChartEmpty height={height} />
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 0 }} barCategoryGap="30%">
          <CartesianGrid stroke={CHART_COLORS.grid} strokeDasharray="4 4" vertical={false} />
          <XAxis dataKey={xKey} tickFormatter={xFormatter} tick={AXIS_TICK} axisLine={{ stroke: CHART_COLORS.grid }} tickLine={false} interval={0} />
          <YAxis allowDecimals={false} tick={AXIS_TICK} axisLine={false} tickLine={false} width={48} />
          <Tooltip cursor={{ fill: CHART_COLORS.mist }} content={<ChartTooltip />} />
          <Bar dataKey={yKey} name={name} fill={color} radius={[3, 3, 0, 0]} {...ANIMATION} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
