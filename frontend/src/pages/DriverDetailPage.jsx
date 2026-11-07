import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { Clock, Pencil, Route, ShieldCheck, TriangleAlert } from 'lucide-react'
import { driversApi } from '../api/drivers'
import { eventsApi } from '../api/events'
import { tripsApi } from '../api/trips'
import useAsync from '../hooks/useAsync'
import { usePageTitle } from '../context/PageTitleContext'
import Card, { BackLink, DetailList, ErrorBlock, KpiCard, LoadingBlock } from '../components/ui/Card'
import Button from '../components/ui/Button'
import Select from '../components/ui/Select'
import { SafetyScore } from '../components/ui/Badges'
import PlateNumber from '../components/ui/PlateNumber'
import TripTape, { TapeLegend } from '../components/TripTape'
import TripsTable from '../components/TripsTable'
import { HourChart, LevelLegend, LevelStackedChart, TypeBarChart } from '../components/charts'
import { DriverFormModal, DriverStatusBadge } from './DriversPage'
import { formatDate, formatHours, formatNumber, toIsoDate } from '../utils/format'

async function fetchAll(loader, params, maxPages = 5) {
  const first = await loader({ ...params, page: 1, size: 100 })
  let items = first.items || []
  const pages = Math.min(maxPages, Math.ceil((first.total || 0) / 100))
  for (let page = 2; page <= pages; page += 1) {
    const next = await loader({ ...params, page, size: 100 })
    items = items.concat(next.items || [])
  }
  return items
}

export function SummaryKpis({ stats }) {
  const byLevel = stats?.by_level || {}
  return (
    <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
      <KpiCard
        label="Điểm an toàn"
        icon={ShieldCheck}
        value={<SafetyScore value={stats?.safety_score} size="lg" />}
        hint={stats?.safety_score == null ? 'Chưa có hành trình trong kỳ' : 'Thang 100, càng cao càng an toàn'}
      />
      <KpiCard label="Hành trình" icon={Route} value={formatNumber(stats?.trips, 0)} hint={`${stats?.days || 30} ngày gần nhất`} />
      <KpiCard label="Giờ lái" icon={Clock} value={formatNumber(stats?.driving_hours, 1)} hint="Tổng giờ các hành trình" />
      <KpiCard
        label="Sự kiện"
        icon={TriangleAlert}
        value={formatNumber(stats?.events, 0)}
        tone={Number(byLevel['3']) > 0 ? 'red' : 'neutral'}
        hint={`M1: ${byLevel['1'] || 0} · M2: ${byLevel['2'] || 0} · M3: ${byLevel['3'] || 0}`}
      />
    </div>
  )
}

export function DayChartCard({ stats, className = '' }) {
  return (
    <Card className={className} title="Sự kiện theo ngày" subtitle={`${stats?.days || 30} ngày gần nhất`} actions={<LevelLegend />}>
      <LevelStackedChart data={stats?.by_day || []} height={260} />
    </Card>
  )
}

export function TypeChartCard({ stats, className = '' }) {
  return (
    <Card className={className} title="Sự kiện theo loại" subtitle={`${stats?.days || 30} ngày gần nhất`}>
      <TypeBarChart data={stats?.by_type || []} height={260} />
    </Card>
  )
}

export function HourChartCard({ stats, className = '' }) {
  return (
    <Card className={className} title="Sự kiện theo giờ trong ngày" subtitle="Nhận diện khung giờ dễ mất tập trung">
      <HourChart data={stats?.by_hour || []} height={260} />
    </Card>
  )
}

export default function DriverDetailPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [days, setDays] = useState(30)
  const [editing, setEditing] = useState(false)
  const driver = useAsync(() => driversApi.get(id), [id])
  const stats = useAsync(() => driversApi.stats(id, days), [id, days])
  usePageTitle(driver.data?.full_name ? `Tài xế · ${driver.data.full_name}` : 'Chi tiết tài xế')

  const [week, setWeek] = useState({ events: [], trips: [], loading: true })
  const weekRange = useMemo(() => {
    const end = new Date()
    const start = new Date()
    start.setDate(start.getDate() - 6)
    start.setHours(0, 0, 0, 0)
    return { start, end }
  }, [id])

  useEffect(() => {
    let cancelled = false
    setWeek((prev) => ({ ...prev, loading: true }))
    const params = { driver_id: id, date_from: toIsoDate(weekRange.start), date_to: toIsoDate(weekRange.end) }
    Promise.all([fetchAll(eventsApi.list, params), fetchAll(tripsApi.list, params)])
      .then(([events, trips]) => {
        if (!cancelled) setWeek({ events, trips, loading: false })
      })
      .catch(() => {
        if (!cancelled) setWeek({ events: [], trips: [], loading: false })
      })
    return () => {
      cancelled = true
    }
  }, [id, weekRange])

  if (driver.loading && !driver.data) return <LoadingBlock />
  if (driver.error && !driver.data) return <ErrorBlock message={driver.error} onRetry={driver.reload} />
  const profile = driver.data
  if (!profile) return null

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="min-w-0">
          <BackLink label="Danh sách tài xế" onClick={() => navigate('/tai-xe')} />
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-[20px] font-semibold text-asphalt">{profile.full_name}</h2>
            <DriverStatusBadge status={profile.status} />
            {profile.vehicle ? <PlateNumber value={profile.vehicle.plate_number} /> : null}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Select
            className="w-40"
            aria-label="Khoảng thống kê"
            options={[
              { value: '7', label: '7 ngày' },
              { value: '30', label: '30 ngày' },
              { value: '90', label: '90 ngày' }
            ]}
            value={String(days)}
            onChange={(event) => setDays(Number(event.target.value))}
          />
          <Button variant="secondary" icon={Pencil} onClick={() => setEditing(true)}>
            Sửa hồ sơ
          </Button>
        </div>
      </div>

      {stats.error && !stats.data ? <ErrorBlock message={stats.error} onRetry={stats.reload} /> : <SummaryKpis stats={stats.data} />}

      <Card
        title="Băng 7 ngày gộp"
        subtitle={`${formatDate(weekRange.start)} — ${formatDate(weekRange.end)} · ${formatNumber(week.events.length, 0)} sự kiện · ${formatNumber(week.trips.length, 0)} hành trình`}
        actions={<TapeLegend />}
      >
        <div className="pt-8">
          <TripTape
            start={weekRange.start}
            end={weekRange.end}
            events={week.events}
            segments={week.trips.map((trip) => ({ start: trip.started_at, end: trip.ended_at || weekRange.end }))}
            ariaLabel="Băng hành trình 7 ngày"
          />
        </div>
        <p className="mt-3 text-[12px] text-slate">
          Mỗi vạch là một sự kiện; nền trắng là thời gian đang lái. Tổng giờ lái trong 7 ngày:{' '}
          <span className="font-semibold text-ink tabular">
            {formatHours(week.trips.reduce((sum, trip) => sum + (trip.duration_minutes || 0), 0) / 60)}
          </span>
        </p>
      </Card>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card className="xl:col-span-4" title="Hồ sơ">
          <DetailList
            columns={1}
            items={[
              { label: 'Giấy phép lái xe', value: <span className="tabular">{profile.license_number} · hạng {profile.license_class}</span> },
              { label: 'Số điện thoại', value: profile.phone || '—' },
              { label: 'Ngày sinh', value: profile.date_of_birth ? formatDate(profile.date_of_birth) : '—' },
              { label: 'Ngày vào làm', value: profile.hire_date ? formatDate(profile.hire_date) : '—' },
              { label: 'Tài khoản đăng nhập', value: profile.email || 'Chưa có tài khoản' },
              { label: 'Xe đang phân công', value: profile.vehicle ? <PlateNumber value={profile.vehicle.plate_number} /> : 'Chưa phân công' }
            ]}
          />
        </Card>
        <DayChartCard className="xl:col-span-8" stats={stats.data} />
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <TypeChartCard className="xl:col-span-5" stats={stats.data} />
        <HourChartCard className="xl:col-span-7" stats={stats.data} />
      </div>

      <Card title="Hành trình trong 7 ngày" flush>
        <TripsTable rows={week.trips.slice(0, 10)} loading={week.loading} hide={['driver']} />
      </Card>

      {editing ? (
        <DriverFormModal
          driver={profile}
          onClose={() => setEditing(false)}
          onSaved={(saved) => {
            setEditing(false)
            driver.setData(saved)
          }}
        />
      ) : null}
    </div>
  )
}
