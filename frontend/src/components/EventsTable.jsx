import { useNavigate } from 'react-router-dom'
import { Camera } from 'lucide-react'
import Table from './ui/Table'
import { LevelBadge, StatusBadge } from './ui/Badges'
import { EventTypeLabel } from './ui/EventTypeIcon'
import PlateNumber from './ui/PlateNumber'
import { formatDate, formatPercent, formatSeconds, formatTime } from '../utils/format'

export default function EventsTable({
  rows,
  loading,
  error,
  hide = [],
  hrefFor = (event) => `/su-kien/${event.id}`,
  timeMode = 'datetime',
  emptyTitle = 'Chưa có sự kiện nào',
  emptyDescription = 'Chưa có sự kiện nào trong khoảng thời gian này.',
  emptyAction
}) {
  const navigate = useNavigate()
  const columns = [
    {
      key: 'started_at',
      title: 'Thời điểm',
      render: (row) => (
        <span className="whitespace-nowrap tabular">
          <span className="font-medium">{formatTime(row.started_at, true)}</span>
          {timeMode === 'datetime' ? <span className="ml-1.5 text-slate">{formatDate(row.started_at)}</span> : null}
        </span>
      )
    },
    { key: 'event_type', title: 'Loại sự kiện', render: (row) => <EventTypeLabel type={row.event_type} level={row.level} /> },
    { key: 'level', title: 'Mức', render: (row) => <LevelBadge level={row.level} /> },
    { key: 'driver', title: 'Tài xế', render: (row) => <span className="whitespace-nowrap">{row.driver?.full_name || '—'}</span> },
    { key: 'vehicle', title: 'Phương tiện', render: (row) => <PlateNumber value={row.vehicle?.plate_number} size="sm" /> },
    { key: 'duration_seconds', title: 'Thời lượng', align: 'right', render: (row) => <span className="whitespace-nowrap tabular">{formatSeconds(row.duration_seconds)}</span> },
    { key: 'confidence', title: 'Độ tin cậy', align: 'right', render: (row) => <span className="tabular">{formatPercent(row.confidence)}</span> },
    { key: 'status', title: 'Trạng thái', render: (row) => <StatusBadge status={row.status} /> },
    {
      key: 'snapshot',
      title: 'Ảnh',
      align: 'center',
      width: 56,
      render: (row) =>
        row.snapshot_url ? (
          <Camera size={16} className="inline text-slate" aria-label="Có khung hình minh chứng" />
        ) : (
          <span className="text-offline">—</span>
        )
    }
  ].filter((column) => !hide.includes(column.key))

  return (
    <Table
      columns={columns}
      rows={rows}
      loading={loading}
      error={error}
      onRowClick={(row) => navigate(hrefFor(row))}
      emptyTitle={emptyTitle}
      emptyDescription={emptyDescription}
      emptyAction={emptyAction}
      minWidth={hide.length > 2 ? 640 : 960}
    />
  )
}
