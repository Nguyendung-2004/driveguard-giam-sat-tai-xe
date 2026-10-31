import { useEffect, useMemo } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { Clock, Gauge, TriangleAlert } from 'lucide-react'
import { tripsApi } from '../api/trips'
import useAsync from '../hooks/useAsync'
import { usePageTitle } from '../context/PageTitleContext'
import Card, { BackLink, DetailList, ErrorBlock, KpiCard, LoadingBlock } from '../components/ui/Card'
import { LevelBadge } from '../components/ui/Badges'
import PlateNumber from '../components/ui/PlateNumber'
import TripTape, { TapeLegend } from '../components/TripTape'
import EventsTable from '../components/EventsTable'
import { TripStatusBadge } from '../components/TripsTable'
import { formatDateTime, formatMinutes, formatNumber } from '../utils/format'

export default function TripDetailPage({ driverMode = false }) {
  const { id } = useParams()
  const navigate = useNavigate()
  usePageTitle(`Hành trình #${id}`)
  const result = useAsync(() => tripsApi.get(id), [id])
  const trip = result.data

  useEffect(() => {
    if (trip?.status !== 'ongoing') return undefined
    const timer = setInterval(() => result.reload(true), 30000)
    return () => clearInterval(timer)
  }, [trip?.status, result.reload])

  const byLevel = useMemo(() => {
    const counts = { 1: 0, 2: 0, 3: 0 }
    ;(trip?.events || []).forEach((event) => {
      counts[event.level] = (counts[event.level] || 0) + 1
    })
    return counts
  }, [trip])

  if (result.loading && !trip) return <LoadingBlock />
  if (result.error && !trip) return <ErrorBlock message={result.error} onRetry={result.reload} />
  if (!trip) return null

  const end = trip.ended_at || new Date()
  const eventHref = (event) => (driverMode ? `/cua-toi/su-kien/${event.id}` : `/su-kien/${event.id}`)

  return (
    <div className="flex flex-col gap-4">
      <div>
        <BackLink label="Danh sách hành trình" onClick={() => navigate(driverMode ? '/cua-toi/hanh-trinh' : '/hanh-trinh')} />
        <div className="flex flex-wrap items-center gap-2.5">
          <h2 className="text-[20px] font-semibold text-asphalt">Hành trình #{trip.id}</h2>
          <PlateNumber value={trip.vehicle?.plate_number} />
          <TripStatusBadge status={trip.status} />
        </div>
        <p className="mt-1 text-[13px] text-slate tabular">
          {formatDateTime(trip.started_at)} — {trip.ended_at ? formatDateTime(trip.ended_at) : 'đang chạy'}
        </p>
      </div>

      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <KpiCard label="Thời lượng" icon={Clock} value={<span className="text-[24px]">{formatMinutes(trip.duration_minutes)}</span>} />
        <KpiCard label="Số sự kiện" icon={TriangleAlert} value={formatNumber(trip.event_count, 0)} hint={`M1: ${byLevel[1]} · M2: ${byLevel[2]} · M3: ${byLevel[3]}`} />
        <KpiCard
          label="Mức cao nhất"
          icon={Gauge}
          value={trip.max_level ? <LevelBadge level={trip.max_level} className="h-8 text-[14px]" /> : <span className="text-[20px] text-safe">Không có</span>}
        />
        <Card>
          <DetailList
            columns={1}
            items={[
              {
                label: 'Tài xế',
                value: trip.driver ? (driverMode ? trip.driver.full_name : <Link className="text-signal hover:underline" to={`/tai-xe/${trip.driver.id}`}>{trip.driver.full_name}</Link>) : '—'
              },
              { label: 'Thiết bị', value: trip.device_id ? `#${trip.device_id}` : '—' }
            ]}
          />
        </Card>
      </div>

      <Card title="Băng hành trình" subtitle="Trục thời gian theo độ dài hành trình. Nhấn vào vạch để mở sự kiện." actions={<TapeLegend />}>
        <div className="pt-8">
          <TripTape start={trip.started_at} end={end} events={trip.events || []} segments={[{ start: trip.started_at, end }]} eventHref={eventHref} />
        </div>
      </Card>

      <Card title="Sự kiện trong hành trình" subtitle="Theo thời gian tăng dần" flush>
        <EventsTable
          rows={trip.events || []}
          hide={['driver', 'vehicle']}
          hrefFor={eventHref}
          emptyTitle="Hành trình an toàn"
          emptyDescription="Không ghi nhận sự kiện nào trong hành trình này."
        />
      </Card>
    </div>
  )
}
