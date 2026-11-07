import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Bus, ChevronRight, Radio, Route, TriangleAlert } from 'lucide-react'
import { statsApi } from '../api/stats'
import { tripsApi } from '../api/trips'
import useAsync from '../hooks/useAsync'
import { usePageTitle } from '../context/PageTitleContext'
import { useMeta } from '../context/MetaContext'
import Card, { ErrorBlock, KpiCard, LoadingBlock } from '../components/ui/Card'
import TripTape, { TapeLegend } from '../components/TripTape'
import { LevelLegend, LevelStackedChart, TypeBarChart } from '../components/charts'
import { LevelBadge, SafetyScore } from '../components/ui/Badges'
import EventTypeIcon from '../components/ui/EventTypeIcon'
import PlateNumber from '../components/ui/PlateNumber'
import EmptyState from '../components/ui/EmptyState'
import { formatDate, formatNumber, formatRelative, formatTime, toIsoDate } from '../utils/format'

const DAY = 24 * 3600000

export default function OverviewPage() {
  usePageTitle('Tổng quan')
  const navigate = useNavigate()
  const { eventLabel } = useMeta()
  const overview = useAsync(() => statsApi.overview(), [])
  const [trips, setTrips] = useState([])
  const [now, setNow] = useState(() => new Date())

  const loadTrips = useCallback(() => {
    tripsApi
      .list({ date_from: toIsoDate(new Date(Date.now() - DAY)), size: 100 })
      .then((page) => setTrips(page.items || []))
      .catch(() => setTrips([]))
  }, [])

  useEffect(() => {
    loadTrips()
    const timer = setInterval(() => {
      setNow(new Date())
      overview.reload(true)
      loadTrips()
    }, 60000)
    return () => clearInterval(timer)
  }, [loadTrips, overview.reload])

  const tapeStart = useMemo(() => new Date(now.getTime() - DAY), [now])

  const segmentsByVehicle = useMemo(() => {
    const map = new Map()
    trips.forEach((trip) => {
      const key = trip.vehicle?.id
      if (!key) return
      if (!map.has(key)) map.set(key, [])
      map.get(key).push({ start: trip.started_at, end: trip.ended_at || now })
    })
    return map
  }, [trips, now])

  if (overview.loading && !overview.data) return <LoadingBlock />
  if (overview.error && !overview.data) return <ErrorBlock message={overview.error} onRetry={overview.reload} />

  const data = overview.data || {}
  const tapes = data.vehicle_tapes || []
  const eventsLast14 = (data.events_by_day || []).reduce((sum, row) => sum + (row.count || 0), 0)

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <KpiCard
          label="Xe trực tuyến"
          icon={Bus}
          tone={data.vehicles_online ? 'safe' : 'neutral'}
          value={
            <>
              {formatNumber(data.vehicles_online, 0)}
              <span className="text-[16px] font-medium text-slate"> / {formatNumber(data.vehicles_total, 0)}</span>
            </>
          }
          hint={`${formatNumber(data.devices_total, 0)} thiết bị · ${formatNumber(data.drivers_total, 0)} tài xế`}
          onClick={() => navigate('/giam-sat')}
        />
        <KpiCard
          label="Hành trình đang chạy"
          icon={Route}
          tone={data.trips_ongoing ? 'signal' : 'neutral'}
          value={formatNumber(data.trips_ongoing, 0)}
          hint="Cập nhật mỗi 60 giây"
          onClick={() => navigate('/hanh-trinh?status=ongoing')}
        />
        <KpiCard
          label="Sự kiện hôm nay"
          icon={TriangleAlert}
          value={formatNumber(data.events_today, 0)}
          tone={data.events_level3_today ? 'red' : 'neutral'}
          hint={
            data.events_level3_today ? (
              <span className="font-semibold text-red">{formatNumber(data.events_level3_today, 0)} sự kiện mức 3 · Nguy hiểm</span>
            ) : (
              'Không có sự kiện mức 3'
            )
          }
          onClick={() => navigate(`/su-kien?date_from=${toIsoDate(now)}&date_to=${toIsoDate(now)}`)}
        />
        <KpiCard
          label="Chờ xử lý"
          icon={Radio}
          tone={data.events_new ? 'amber' : 'safe'}
          value={formatNumber(data.events_new, 0)}
          hint="Sự kiện ở trạng thái Mới"
          onClick={() => navigate('/su-kien?status=new')}
        />
      </div>

      <Card
        title="Băng hành trình 24 giờ"
        subtitle={`Từ ${formatTime(tapeStart)} ${formatDate(tapeStart)} đến ${formatTime(now)} hôm nay`}
        actions={<TapeLegend />}
        bodyClassName="px-4 sm:px-5"
      >
        {tapes.length === 0 ? (
          <EmptyState title="Chưa có phương tiện" description="Thêm phương tiện để theo dõi băng hành trình." />
        ) : (
          <ul className="divide-y divide-line">
            {tapes.map((tape) => (
              <li key={tape.vehicle?.id} className="grid grid-cols-1 items-center gap-2 py-3 md:grid-cols-[210px_minmax(0,1fr)] md:gap-5">
                <div className="flex min-w-0 items-center gap-2.5 md:flex-col md:items-start md:gap-1">
                  <PlateNumber value={tape.vehicle?.plate_number} />
                  <span className="truncate text-[13px] text-slate">
                    {tape.driver?.full_name || 'Chưa phân công tài xế'}
                    <span className="ml-1.5 text-ink tabular">· {formatNumber(tape.events?.length || 0, 0)} sự kiện</span>
                  </span>
                </div>
                <TripTape
                  start={tapeStart}
                  end={now}
                  events={tape.events || []}
                  segments={segmentsByVehicle.get(tape.vehicle?.id) || []}
                  ariaLabel={`Băng hành trình xe ${tape.vehicle?.plate_number}`}
                />
              </li>
            ))}
          </ul>
        )}
      </Card>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card
          className="xl:col-span-7"
          title="Sự kiện 14 ngày gần nhất"
          subtitle={`Tổng ${formatNumber(eventsLast14, 0)} sự kiện, chồng theo mức`}
          actions={<LevelLegend />}
        >
          <LevelStackedChart data={data.events_by_day || []} height={280} />
        </Card>
        <Card className="xl:col-span-5" title="Sự kiện theo loại" subtitle="7 ngày gần nhất">
          <TypeBarChart data={data.events_by_type_7d || []} height={280} />
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card
          className="xl:col-span-5"
          title="Tài xế rủi ro cao"
          subtitle="Điểm an toàn thấp nhất 30 ngày"
          actions={
            <Link to="/thong-ke" className="text-[13px] font-medium text-signal hover:underline">
              Xem xếp hạng
            </Link>
          }
          flush
        >
          {(data.top_risk_drivers || []).length === 0 ? (
            <EmptyState compact title="Chưa có dữ liệu tài xế" />
          ) : (
            <ol className="divide-y divide-line">
              {data.top_risk_drivers.map((row, index) => (
                <li key={row.driver?.id}>
                  <Link to={`/tai-xe/${row.driver?.id}`} className="flex items-center gap-3 px-4 py-3 hover:bg-mist sm:px-5">
                    <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] border border-line text-[12px] font-semibold text-slate tabular">
                      {index + 1}
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[14px] font-medium text-ink">{row.driver?.full_name}</span>
                      <span className="block text-[12px] text-slate tabular">{formatNumber(row.events, 0)} sự kiện</span>
                    </span>
                    <span className="text-right">
                      <SafetyScore value={row.safety_score} />
                      <span className="block text-[11px] text-slate">điểm an toàn</span>
                    </span>
                  </Link>
                </li>
              ))}
            </ol>
          )}
        </Card>
        <Card
          className="xl:col-span-7"
          title="Sự kiện mới nhất"
          actions={
            <Link to="/su-kien" className="text-[13px] font-medium text-signal hover:underline">
              Xem tất cả
            </Link>
          }
          flush
        >
          {(data.recent_events || []).length === 0 ? (
            <EmptyState compact title="Chưa có sự kiện nào trong khoảng thời gian này." />
          ) : (
            <ul className="divide-y divide-line">
              {data.recent_events.map((event) => (
                <li key={event.id}>
                  <Link to={`/su-kien/${event.id}`} className="flex items-center gap-3 px-4 py-2.5 hover:bg-mist sm:px-5">
                    <EventTypeIcon type={event.event_type} level={event.level} size={18} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[14px] font-medium text-ink">{eventLabel(event.event_type)}</span>
                      <span className="flex min-w-0 items-center gap-2 text-[12px] text-slate">
                        <PlateNumber value={event.vehicle?.plate_number} size="sm" />
                        <span className="truncate">{event.driver?.full_name}</span>
                      </span>
                    </span>
                    <span className="flex shrink-0 flex-col items-end gap-1">
                      <LevelBadge level={event.level} compact />
                      <span className="text-[12px] text-slate tabular">{formatRelative(event.started_at, now)}</span>
                    </span>
                    <ChevronRight size={16} className="hidden shrink-0 text-offline sm:block" />
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  )
}
