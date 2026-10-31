import { useNavigate } from 'react-router-dom'
import Table from './ui/Table'
import { Badge, LevelBadge } from './ui/Badges'
import PlateNumber from './ui/PlateNumber'
import { formatDateTime, formatMinutes, formatNumber, formatTime } from '../utils/format'
import { TRIP_STATUSES } from '../utils/labels'

export function TripStatusBadge({ status }) {
  return status === 'ongoing' ? (
    <Badge tone="info">
      <span className="live-dot h-1.5 w-1.5 rounded-full bg-signal" />
      {TRIP_STATUSES.ongoing}
    </Badge>
  ) : (
    <Badge tone="neutral">{TRIP_STATUSES[status] || status}</Badge>
  )
}

export default function TripsTable({ rows, loading, error, hide = [], hrefFor = (trip) => `/hanh-trinh/${trip.id}`, emptyTitle = 'Chưa có hành trình nào', emptyDescription }) {
  const navigate = useNavigate()
  const columns = [
    { key: 'id', title: 'Mã', width: 72, render: (row) => <span className="font-medium text-signal tabular">#{row.id}</span> },
    { key: 'driver', title: 'Tài xế', render: (row) => <span className="whitespace-nowrap">{row.driver?.full_name || '—'}</span> },
    { key: 'vehicle', title: 'Phương tiện', render: (row) => <PlateNumber value={row.vehicle?.plate_number} size="sm" /> },
    { key: 'started_at', title: 'Bắt đầu', render: (row) => <span className="whitespace-nowrap tabular">{formatDateTime(row.started_at)}</span> },
    {
      key: 'ended_at',
      title: 'Kết thúc',
      render: (row) => <span className="whitespace-nowrap tabular">{row.ended_at ? formatTime(row.ended_at) : '—'}</span>
    },
    { key: 'duration_minutes', title: 'Thời lượng', render: (row) => <span className="whitespace-nowrap tabular">{formatMinutes(row.duration_minutes)}</span> },
    { key: 'event_count', title: 'Sự kiện', align: 'right', render: (row) => <span className="tabular">{formatNumber(row.event_count, 0)}</span> },
    {
      key: 'max_level',
      title: 'Mức cao nhất',
      render: (row) => (row.max_level ? <LevelBadge level={row.max_level} /> : <span className="text-[12px] text-safe">Không có sự kiện</span>)
    },
    { key: 'status', title: 'Trạng thái', render: (row) => <TripStatusBadge status={row.status} /> }
  ].filter((column) => !hide.includes(column.key))

  return (
    <Table
      columns={columns}
      rows={rows}
      loading={loading}
      error={error}
      onRowClick={(row) => navigate(hrefFor(row))}
      emptyTitle={emptyTitle}
      emptyDescription={emptyDescription || 'Chưa có hành trình nào trong khoảng thời gian này.'}
      minWidth={880}
    />
  )
}
