import { useState } from 'react'
import { Link } from 'react-router-dom'
import { statsApi } from '../api/stats'
import useAsync from '../hooks/useAsync'
import { usePageTitle } from '../context/PageTitleContext'
import { useMeta } from '../context/MetaContext'
import Card, { ErrorBlock, KpiCard, LoadingBlock } from '../components/ui/Card'
import Select from '../components/ui/Select'
import Table from '../components/ui/Table'
import { SafetyScore } from '../components/ui/Badges'
import { EventTypeLabel } from '../components/ui/EventTypeIcon'
import { HourChart, LevelLegend, SimpleBarChart, TypeBarChart } from '../components/charts'
import { formatHours, formatNumber, formatPercent } from '../utils/format'

const WEEKDAY_SHORT = { 'Thứ Hai': 'T2', 'Thứ Ba': 'T3', 'Thứ Tư': 'T4', 'Thứ Năm': 'T5', 'Thứ Sáu': 'T6', 'Thứ Bảy': 'T7', 'Chủ Nhật': 'CN' }

const STATUS_BARS = {
  new: 'bg-signal',
  acknowledged: 'bg-amber',
  resolved: 'bg-safe',
  false_alarm: 'bg-offline'
}

export default function StatsPage() {
  usePageTitle('Thống kê hành vi')
  const { statusLabel } = useMeta()
  const [days, setDays] = useState(30)
  const behavior = useAsync(() => statsApi.behavior(days), [days])
  const ranking = useAsync(() => statsApi.drivers(days), [days])

  const data = behavior.data
  const byLevel = data?.by_level || {}
  const total = ['1', '2', '3'].reduce((sum, key) => sum + (Number(byLevel[key]) || 0), 0)
  const statuses = data?.status_breakdown || {}
  const statusTotal = Object.values(statuses).reduce((sum, value) => sum + (Number(value) || 0), 0)

  const columns = [
    {
      key: 'rank',
      title: 'Hạng',
      width: 64,
      render: (_, index) => (
        <span className="flex h-7 w-7 items-center justify-center rounded-[6px] border border-line text-[12px] font-semibold text-slate tabular">{index + 1}</span>
      )
    },
    {
      key: 'driver',
      title: 'Tài xế',
      render: (row) => (
        <Link to={`/tai-xe/${row.driver?.id}`} className="font-semibold whitespace-nowrap text-signal hover:underline">
          {row.driver?.full_name}
        </Link>
      )
    },
    { key: 'safety_score', title: 'Điểm an toàn', align: 'right', render: (row) => <SafetyScore value={row.safety_score} /> },
    { key: 'trips', title: 'Hành trình', align: 'right', render: (row) => <span className="tabular">{formatNumber(row.trips, 0)}</span> },
    { key: 'driving_hours', title: 'Giờ lái', align: 'right', render: (row) => <span className="whitespace-nowrap tabular">{formatHours(row.driving_hours)}</span> },
    { key: 'events', title: 'Sự kiện', align: 'right', render: (row) => <span className="tabular">{formatNumber(row.events, 0)}</span> },
    {
      key: 'level3',
      title: 'Mức 3',
      align: 'right',
      render: (row) => <span className={`tabular ${row.level3 ? 'font-semibold text-red' : 'text-slate'}`}>{formatNumber(row.level3, 0)}</span>
    },
    {
      key: 'top_event_type',
      title: 'Hành vi thường gặp',
      render: (row) => (row.top_event_type ? <EventTypeLabel type={row.top_event_type} /> : <span className="text-slate">—</span>)
    }
  ]

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-[13px] text-slate">Phân tích sự kiện của toàn đội xe, bỏ qua giới hạn theo xe.</p>
        <Select
          className="w-44"
          aria-label="Khoảng thống kê"
          options={[
            { value: '7', label: '7 ngày gần nhất' },
            { value: '30', label: '30 ngày gần nhất' },
            { value: '90', label: '90 ngày gần nhất' }
          ]}
          value={String(days)}
          onChange={(event) => setDays(Number(event.target.value))}
        />
      </div>

      {behavior.loading && !data ? (
        <LoadingBlock />
      ) : behavior.error && !data ? (
        <ErrorBlock message={behavior.error} onRetry={behavior.reload} />
      ) : (
        <>
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            <KpiCard label="Tổng sự kiện" value={formatNumber(total, 0)} hint={`${days} ngày gần nhất`} />
            <KpiCard label="M1 · Nhắc nhở" tone="amber" value={formatNumber(byLevel['1'] || 0, 0)} hint={total ? formatPercent((byLevel['1'] || 0) / total) : '—'} />
            <KpiCard label="M2 · Cảnh báo" tone="orange" value={formatNumber(byLevel['2'] || 0, 0)} hint={total ? formatPercent((byLevel['2'] || 0) / total) : '—'} />
            <KpiCard label="M3 · Nguy hiểm" tone="red" value={formatNumber(byLevel['3'] || 0, 0)} hint={total ? formatPercent((byLevel['3'] || 0) / total) : '—'} />
          </div>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
            <Card className="xl:col-span-7" title="Sự kiện theo giờ trong ngày" subtitle="Chồng theo mức" actions={<LevelLegend />}>
              <HourChart data={data?.by_hour || []} height={260} />
            </Card>
            <Card className="xl:col-span-5" title="Sự kiện theo loại">
              <TypeBarChart data={data?.by_type || []} height={260} />
            </Card>
          </div>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
            <Card className="xl:col-span-7" title="Sự kiện theo thứ trong tuần">
              <SimpleBarChart data={data?.by_weekday || []} xKey="label" xFormatter={(label) => WEEKDAY_SHORT[label] || label} height={220} />
            </Card>
            <Card className="xl:col-span-5" title="Tình trạng xử lý" subtitle={`${formatNumber(statusTotal, 0)} sự kiện`}>
              <ul className="flex flex-col gap-3.5">
                {['new', 'acknowledged', 'resolved', 'false_alarm'].map((key) => {
                  const value = Number(statuses[key]) || 0
                  const ratio = statusTotal ? value / statusTotal : 0
                  return (
                    <li key={key}>
                      <div className="mb-1 flex items-center justify-between text-[13px]">
                        <Link to={`/su-kien?status=${key}`} className="font-medium text-ink hover:text-signal">
                          {statusLabel(key)}
                        </Link>
                        <span className="text-slate tabular">
                          <span className="font-semibold text-ink">{formatNumber(value, 0)}</span> · {formatPercent(ratio)}
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-[4px] bg-mist">
                        <div className={`h-full ${STATUS_BARS[key]}`} style={{ width: `${ratio * 100}%` }} />
                      </div>
                    </li>
                  )
                })}
              </ul>
            </Card>
          </div>
        </>
      )}

      <Card title="Xếp hạng tài xế theo điểm an toàn" subtitle="Rủi ro cao ở trên; tài xế chưa có hành trình xếp cuối" flush>
        <Table
          columns={columns}
          rows={ranking.data}
          rowKey={(row) => row.driver?.id}
          loading={ranking.loading}
          error={ranking.error}
          minWidth={860}
          emptyTitle="Chưa có dữ liệu tài xế"
        />
      </Card>
    </div>
  )
}
