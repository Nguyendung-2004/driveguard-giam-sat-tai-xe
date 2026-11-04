import { Link } from 'react-router-dom'
import { UserX } from 'lucide-react'
import { meApi } from '../../api/me'
import useAsync from '../../hooks/useAsync'
import { usePageTitle } from '../../context/PageTitleContext'
import { useMeta } from '../../context/MetaContext'
import Card, { DetailList, ErrorBlock, LoadingBlock } from '../../components/ui/Card'
import EmptyState from '../../components/ui/EmptyState'
import PlateNumber from '../../components/ui/PlateNumber'
import { LevelBadge } from '../../components/ui/Badges'
import EventTypeIcon from '../../components/ui/EventTypeIcon'
import { DayChartCard, HourChartCard, SummaryKpis, TypeChartCard } from '../DriverDetailPage'
import { DriverStatusBadge } from '../DriversPage'
import { formatDate, formatDateTime } from '../../utils/format'

export default function MySummaryPage() {
  usePageTitle('Tổng quan của tôi')
  const { eventLabel } = useMeta()
  const result = useAsync(() => meApi.summary(), [])

  if (result.loading && !result.data) return <LoadingBlock />
  if (result.error && !result.data) {
    if (result.error.includes('chưa được liên kết')) {
      return (
        <Card>
          <EmptyState icon={UserX} title="Tài khoản chưa được liên kết hồ sơ tài xế" description="Liên hệ quản lý đội xe để liên kết tài khoản với hồ sơ của bạn." />
        </Card>
      )
    }
    return <ErrorBlock message={result.error} onRetry={result.reload} />
  }

  const data = result.data
  const driver = data.driver || {}

  return (
    <div className="flex flex-col gap-4">
      <SummaryKpis stats={data} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card className="xl:col-span-4" title="Hồ sơ của tôi">
          <DetailList
            columns={1}
            items={[
              { label: 'Họ và tên', value: driver.full_name },
              { label: 'Trạng thái', value: driver.status ? <DriverStatusBadge status={driver.status} /> : '—' },
              { label: 'Giấy phép lái xe', value: driver.license_number ? `${driver.license_number} · hạng ${driver.license_class}` : '—' },
              { label: 'Xe đang phân công', value: driver.vehicle ? <PlateNumber value={driver.vehicle.plate_number} /> : 'Chưa phân công' },
              { label: 'Ngày vào làm', value: driver.hire_date ? formatDate(driver.hire_date) : '—' }
            ]}
          />
        </Card>
        <Card
          className="xl:col-span-8"
          title="Sự kiện gần đây"
          actions={
            <Link to="/cua-toi/su-kien" className="text-[13px] font-medium text-signal hover:underline">
              Xem tất cả
            </Link>
          }
          flush
        >
          {(data.recent_events || []).length === 0 ? (
            <EmptyState compact title="Chưa có sự kiện nào trong khoảng thời gian này." description="Tiếp tục giữ thói quen lái xe an toàn." />
          ) : (
            <ul className="divide-y divide-line">
              {data.recent_events.map((event) => (
                <li key={event.id}>
                  <Link to={`/cua-toi/su-kien/${event.id}`} className="flex items-center gap-3 px-4 py-3 hover:bg-mist sm:px-5">
                    <EventTypeIcon type={event.event_type} level={event.level} size={18} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[14px] font-medium text-ink">{eventLabel(event.event_type)}</span>
                      <span className="block text-[12px] text-slate tabular">{formatDateTime(event.started_at)}</span>
                    </span>
                    <LevelBadge level={event.level} />
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <DayChartCard className="xl:col-span-7" stats={data} />
        <TypeChartCard className="xl:col-span-5" stats={data} />
      </div>
      <HourChartCard stats={data} />
    </div>
  )
}
