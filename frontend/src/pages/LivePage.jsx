import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { IdCard, RefreshCw, VideoOff, Wifi, WifiOff } from 'lucide-react'
import { liveApi } from '../api/live'
import { eventsApi } from '../api/events'
import useLiveSocket from '../hooks/useLiveSocket'
import { usePageTitle } from '../context/PageTitleContext'
import { useMeta } from '../context/MetaContext'
import { useToast } from '../context/ToastContext'
import { errorMessage } from '../api/client'
import Button from '../components/ui/Button'
import Card, { ErrorBlock, LoadingBlock } from '../components/ui/Card'
import { DeviceStatus, LevelBadge } from '../components/ui/Badges'
import EventTypeIcon from '../components/ui/EventTypeIcon'
import PlateNumber from '../components/ui/PlateNumber'
import EmptyState from '../components/ui/EmptyState'
import { LEVEL_TONES, STATE_BORDER } from '../utils/labels'
import { formatMinutes, formatNumber, formatPercent, formatRelative, formatTime, parseDateTime } from '../utils/format'

const FRAME_TTL = 15000

const STATE_TONE = {
  normal: 'text-safe',
  level1: 'text-amber',
  level2: 'text-orange',
  level3: 'text-red',
  no_face: 'text-slate',
  calibrating: 'text-slate',
  offline: 'text-offline'
}

const STATE_DOT = {
  normal: 'bg-safe',
  level1: 'bg-amber',
  level2: 'bg-orange',
  level3: 'bg-red',
  no_face: 'bg-slate',
  calibrating: 'bg-slate',
  offline: 'bg-offline'
}

const FILTERS = [
  { key: 'all', label: 'Tất cả' },
  { key: 'alert', label: 'Đang cảnh báo' },
  { key: 'online', label: 'Trực tuyến' },
  { key: 'offline', label: 'Ngoại tuyến' }
]

function vehicleState(item) {
  if (!item.device || item.device.status !== 'online' || !item.telemetry) return 'offline'
  return item.telemetry.state || 'normal'
}

function Metric({ label, value }) {
  return (
    <div className="min-w-0">
      <p className="text-[11px] font-medium text-slate">{label}</p>
      <p className="truncate text-[14px] font-semibold text-ink tabular">{value}</p>
    </div>
  )
}

function ConnectionBadge({ status }) {
  const map = {
    open: { icon: Wifi, text: 'Đang nhận dữ liệu thời gian thực', className: 'bg-safe-soft text-safe' },
    connecting: { icon: Wifi, text: 'Đang kết nối thời gian thực', className: 'bg-signal-soft text-signal' },
    reconnecting: { icon: WifiOff, text: 'Mất kết nối, đang thử lại', className: 'bg-amber-soft text-amber' },
    unauthorized: { icon: WifiOff, text: 'Phiên không đủ quyền nhận dữ liệu', className: 'bg-red-soft text-red' },
    closed: { icon: WifiOff, text: 'Chưa kết nối', className: 'bg-mist text-slate' }
  }
  const item = map[status] || map.closed
  return (
    <span className={`inline-flex h-8 items-center gap-2 rounded-[6px] px-2.5 text-[13px] font-medium ${item.className}`}>
      {status === 'open' ? <span className="live-dot h-2 w-2 rounded-full bg-safe" /> : <item.icon size={16} />}
      {item.text}
    </span>
  )
}

function LiveVehicleCard({ item, frame, now }) {
  const { stateLabel, eventLabel } = useMeta()
  const state = vehicleState(item)
  const telemetry = state === 'offline' ? null : item.telemetry
  const frameFresh = frame && state !== 'offline' && now - frame.receivedAt < FRAME_TTL
  const tripStarted = parseDateTime(item.trip?.started_at)
  const alerts = telemetry?.active_alerts || []

  return (
    <article
      className={`flex min-w-0 flex-col rounded-[8px] border border-l-4 border-line bg-paper ${STATE_BORDER[state]}`}
      data-testid="live-vehicle-card"
      data-state={state}
    >
      <header className="flex items-start justify-between gap-2 px-3.5 pt-3 pb-2.5">
        <div className="min-w-0">
          <PlateNumber value={item.vehicle?.plate_number} />
          <p className="mt-1 truncate text-[12px] text-slate">{item.vehicle?.name}</p>
        </div>
        <DeviceStatus status={item.device?.status} />
      </header>

      <div className="relative mx-3.5 aspect-[4/3] overflow-hidden rounded-[6px] bg-asphalt">
        {frameFresh ? (
          <img src={frame.image} alt={`Khung hình trực tiếp xe ${item.vehicle?.plate_number}`} className="h-full w-full object-cover" />
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-2 px-4 text-center text-offline">
            <VideoOff size={22} />
            <span className="text-[12px]">
              {state === 'offline' ? 'Thiết bị ngoại tuyến' : 'Chưa nhận khung hình trực tiếp'}
            </span>
          </div>
        )}
        <span className={`absolute top-2 left-2 inline-flex h-6 items-center gap-1.5 rounded-[4px] bg-paper px-2 text-[12px] font-semibold ${STATE_TONE[state]}`}>
          <span className={`h-2 w-2 rounded-full ${STATE_DOT[state]}`} />
          {stateLabel(state)}
        </span>
        {frameFresh ? (
          <span className="absolute right-2 bottom-2 inline-flex h-6 items-center gap-1.5 rounded-[4px] bg-asphalt px-2 text-[11px] font-semibold text-white tabular">
            <span className="live-dot h-1.5 w-1.5 rounded-full bg-red" />
            TRỰC TIẾP · {formatTime(frame.captured_at, true)}
          </span>
        ) : null}
      </div>

      <div className="flex flex-col gap-3 px-3.5 py-3">
        <div className="flex items-center justify-between gap-2 text-[13px]">
          <span className="flex min-w-0 items-center gap-1.5 text-ink">
            <IdCard size={16} className="shrink-0 text-slate" />
            <span className="truncate">{item.driver?.full_name || 'Chưa phân công tài xế'}</span>
          </span>
          {item.trip ? (
            <Link to={`/hanh-trinh/${item.trip.id}`} className="shrink-0 text-[12px] font-medium text-signal tabular hover:underline">
              Hành trình {tripStarted ? formatMinutes((now - tripStarted.getTime()) / 60000) : ''}
            </Link>
          ) : (
            <span className="shrink-0 text-[12px] text-slate">Không có hành trình</span>
          )}
        </div>

        <div className="grid grid-cols-4 gap-2 rounded-[6px] border border-line px-2.5 py-2">
          <Metric label="EAR" value={telemetry?.ear != null ? formatNumber(telemetry.ear, 2) : '—'} />
          <Metric label="PERCLOS" value={telemetry?.perclos != null ? formatPercent(telemetry.perclos) : '—'} />
          <Metric label="Yaw" value={telemetry?.yaw != null ? `${formatNumber(telemetry.yaw, 0)}°` : '—'} />
          <Metric label="FPS" value={telemetry?.fps != null ? formatNumber(telemetry.fps, 1) : '—'} />
        </div>

        <div className="min-h-[26px]">
          {alerts.length ? (
            <ul className="flex flex-wrap gap-1.5">
              {alerts.map((alert) => {
                const tone = LEVEL_TONES[alert.level] || LEVEL_TONES[1]
                return (
                  <li
                    key={`${alert.event_type}-${alert.level}`}
                    className={`inline-flex h-6 items-center gap-1.5 rounded-[4px] border-l-[3px] px-2 text-[12px] font-semibold ${tone.bg} ${tone.text} ${tone.border}`}
                  >
                    <EventTypeIcon type={alert.event_type} level={alert.level} size={14} />
                    {eventLabel(alert.event_type)}
                  </li>
                )
              })}
            </ul>
          ) : (
            <p className="text-[12px] text-slate">{state === 'offline' ? 'Không có dữ liệu trực tiếp' : 'Không có cảnh báo đang hoạt động'}</p>
          )}
        </div>
      </div>

      <footer className="mt-auto flex items-center justify-between gap-2 border-t border-line px-3.5 py-2.5 text-[12px]">
        {item.last_event ? (
          <Link to={`/su-kien/${item.last_event.id}`} className="flex min-w-0 items-center gap-1.5 text-ink hover:text-signal">
            <EventTypeIcon type={item.last_event.event_type} level={item.last_event.level} size={14} />
            <span className="truncate">{eventLabel(item.last_event.event_type)}</span>
            <span className="shrink-0 text-slate tabular">· {formatRelative(item.last_event.started_at, new Date(now))}</span>
          </Link>
        ) : (
          <span className="text-slate">Chưa có sự kiện</span>
        )}
        <span className="shrink-0 text-slate tabular">
          Hôm nay <span className="font-semibold text-ink">{formatNumber(item.events_today || 0, 0)}</span>
        </span>
      </footer>
    </article>
  )
}

export default function LivePage() {
  usePageTitle('Giám sát trực tiếp')
  const navigate = useNavigate()
  const toast = useToast()
  const { eventLabel, levelLabel } = useMeta()
  const [fleet, setFleet] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [frames, setFrames] = useState({})
  const [feed, setFeed] = useState([])
  const [filter, setFilter] = useState('all')
  const [now, setNow] = useState(() => Date.now())
  const knownVehicles = useRef(new Set())
  const reloadTimer = useRef(null)

  const loadFleet = useCallback((silent = false) => {
    if (!silent) setLoading(true)
    return liveApi
      .fleet()
      .then((items) => {
        setFleet(items || [])
        knownVehicles.current = new Set((items || []).map((item) => item.vehicle?.id))
        setError('')
      })
      .catch((err) => setError(errorMessage(err)))
      .finally(() => setLoading(false))
  }, [])

  const scheduleReload = useCallback(() => {
    if (reloadTimer.current) return
    reloadTimer.current = setTimeout(() => {
      reloadTimer.current = null
      loadFleet(true)
    }, 1500)
  }, [loadFleet])

  useEffect(() => {
    loadFleet()
    eventsApi
      .list({ size: 15 })
      .then((page) => setFeed(page.items || []))
      .catch(() => setFeed([]))
    const tick = setInterval(() => setNow(Date.now()), 5000)
    const refresh = setInterval(() => loadFleet(true), 60000)
    return () => {
      clearInterval(tick)
      clearInterval(refresh)
      clearTimeout(reloadTimer.current)
    }
  }, [loadFleet])

  const updateVehicle = useCallback(
    (vehicleId, updater) => {
      if (!knownVehicles.current.has(vehicleId)) {
        scheduleReload()
        return
      }
      setFleet((list) => list.map((item) => (item.vehicle?.id === vehicleId ? updater(item) : item)))
    },
    [scheduleReload]
  )

  const handleMessage = useCallback(
    (message) => {
      const { type, data } = message
      if (!data) return
      if (type === 'telemetry') {
        updateVehicle(data.vehicle_id, (item) => ({
          ...item,
          telemetry: data.telemetry,
          device: item.device
            ? { ...item.device, status: 'online', last_seen_at: data.telemetry?.updated_at || item.device.last_seen_at }
            : item.device
        }))
      } else if (type === 'frame') {
        setFrames((map) => ({ ...map, [data.vehicle_id]: { image: data.image, captured_at: data.captured_at, receivedAt: Date.now() } }))
      } else if (type === 'device_status') {
        updateVehicle(data.vehicle_id, (item) => ({
          ...item,
          device: item.device ? { ...item.device, status: data.status } : item.device,
          telemetry: data.status === 'offline' ? null : item.telemetry
        }))
        if (data.status === 'offline') {
          setFrames((map) => {
            const next = { ...map }
            delete next[data.vehicle_id]
            return next
          })
        }
      } else if (type === 'trip') {
        const trip = data.trip
        if (!trip?.vehicle?.id) return
        updateVehicle(trip.vehicle.id, (item) => ({
          ...item,
          trip: data.action === 'started' ? { id: trip.id, started_at: trip.started_at } : null,
          driver: data.action === 'started' && trip.driver ? trip.driver : item.driver
        }))
      } else if (type === 'event') {
        setFeed((list) => [data, ...list.filter((event) => event.id !== data.id)].slice(0, 50))
        if (data.vehicle?.id) {
          updateVehicle(data.vehicle.id, (item) => ({
            ...item,
            last_event: data,
            events_today: (item.events_today || 0) + 1
          }))
        }
        if (Number(data.level) === 3) {
          toast.push({
            tone: 'danger',
            duration: 8000,
            title: `M3 · ${levelLabel(3)}: ${eventLabel(data.event_type)}`,
            message: `${data.vehicle?.plate_number || 'Không rõ xe'} · ${data.driver?.full_name || 'Không rõ tài xế'} · ${formatTime(data.started_at, true)}`,
            action: (
              <button type="button" onClick={() => navigate(`/su-kien/${data.id}`)} className="text-[13px] font-semibold text-signal hover:underline">
                Xem chi tiết sự kiện
              </button>
            )
          })
        }
      }
    },
    [updateVehicle, toast, navigate, eventLabel, levelLabel]
  )

  const socketStatus = useLiveSocket(handleMessage)

  const counts = useMemo(() => {
    const result = { all: fleet.length, alert: 0, online: 0, offline: 0, trips: 0 }
    fleet.forEach((item) => {
      const state = vehicleState(item)
      if (state === 'offline') result.offline += 1
      else result.online += 1
      if (['level1', 'level2', 'level3'].includes(state)) result.alert += 1
      if (item.trip) result.trips += 1
    })
    return result
  }, [fleet])

  const visible = useMemo(
    () =>
      fleet.filter((item) => {
        const state = vehicleState(item)
        if (filter === 'alert') return ['level1', 'level2', 'level3'].includes(state)
        if (filter === 'online') return state !== 'offline'
        if (filter === 'offline') return state === 'offline'
        return true
      }),
    [fleet, filter]
  )

  if (loading && fleet.length === 0 && !error) return <LoadingBlock />
  if (error && fleet.length === 0) return <ErrorBlock message={error} onRetry={() => loadFleet()} />

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
        <div className="flex flex-wrap items-center gap-1 rounded-[8px] border border-line bg-paper p-1" role="tablist" aria-label="Lọc phương tiện">
          {FILTERS.map((item) => (
            <button
              key={item.key}
              type="button"
              role="tab"
              aria-selected={filter === item.key}
              onClick={() => setFilter(item.key)}
              className={`h-8 rounded-[6px] px-3 text-[13px] font-medium ${filter === item.key ? 'bg-signal-soft text-signal' : 'text-slate hover:bg-mist hover:text-ink'}`}
            >
              {item.label}
              <span className="ml-1.5 tabular">{counts[item.key]}</span>
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[13px] text-slate tabular">{counts.trips} hành trình đang chạy</span>
          <ConnectionBadge status={socketStatus} />
          <Button variant="secondary" size="sm" icon={RefreshCw} onClick={() => loadFleet(true)}>
            Làm mới
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div>
          {visible.length === 0 ? (
            <Card>
              <EmptyState
                title={fleet.length ? 'Không có xe nào khớp bộ lọc' : 'Chưa có phương tiện'}
                description={fleet.length ? 'Chọn bộ lọc khác để xem các xe còn lại.' : 'Thêm phương tiện và gắn thiết bị biên để bắt đầu giám sát.'}
              />
            </Card>
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 2xl:grid-cols-3">
              {visible.map((item) => (
                <LiveVehicleCard key={item.vehicle?.id} item={item} frame={frames[item.vehicle?.id]} now={now} />
              ))}
            </div>
          )}
        </div>

        <Card title="Luồng sự kiện" subtitle="Cập nhật theo thời gian thực" flush className="lg:sticky lg:top-[72px]">
          {feed.length === 0 ? (
            <EmptyState compact title="Chưa có sự kiện nào" description="Sự kiện mới từ thiết bị biên sẽ xuất hiện tại đây." />
          ) : (
            <ul className="max-h-[calc(100vh-180px)] divide-y divide-line overflow-y-auto" data-testid="live-feed">
              {feed.map((event) => {
                const tone = LEVEL_TONES[event.level] || LEVEL_TONES[1]
                return (
                  <li key={event.id}>
                    <Link to={`/su-kien/${event.id}`} className={`flex gap-2.5 border-l-[3px] px-3.5 py-2.5 hover:bg-mist ${tone.border}`}>
                      <EventTypeIcon type={event.event_type} level={event.level} size={16} className="mt-0.5" />
                      <span className="min-w-0 flex-1">
                        <span className="flex items-center justify-between gap-2">
                          <span className="truncate text-[13px] font-semibold text-ink">{eventLabel(event.event_type)}</span>
                          <span className="shrink-0 text-[12px] text-slate tabular">{formatTime(event.started_at, true)}</span>
                        </span>
                        <span className="mt-1 flex items-center gap-2 text-[12px] text-slate">
                          <LevelBadge level={event.level} compact />
                          <span className="truncate">
                            {event.vehicle?.plate_number} · {event.driver?.full_name}
                          </span>
                        </span>
                      </span>
                    </Link>
                  </li>
                )
              })}
            </ul>
          )}
        </Card>
      </div>
    </div>
  )
}
