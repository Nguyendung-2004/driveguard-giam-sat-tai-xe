import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { CheckCheck, ImageOff } from 'lucide-react'
import { eventsApi } from '../api/events'
import { tripsApi } from '../api/trips'
import { errorMessage } from '../api/client'
import useAsync from '../hooks/useAsync'
import { usePageTitle } from '../context/PageTitleContext'
import { useMeta } from '../context/MetaContext'
import { useToast } from '../context/ToastContext'
import Card, { BackLink, DetailList, ErrorBlock, LoadingBlock } from '../components/ui/Card'
import Button from '../components/ui/Button'
import { Textarea } from '../components/ui/Input'
import { LevelBadge, StatusBadge } from '../components/ui/Badges'
import EventTypeIcon from '../components/ui/EventTypeIcon'
import PlateNumber from '../components/ui/PlateNumber'
import EmptyState from '../components/ui/EmptyState'
import TripTape, { TapeLegend } from '../components/TripTape'
import { EVENT_STATUS_TONES } from '../utils/labels'
import { formatDateTime, formatNumber, formatPercent, formatSeconds } from '../utils/format'

const METRIC_LABELS = {
  ear: { label: 'EAR — độ mở mắt', format: (v) => formatNumber(v, 3) },
  mar: { label: 'MAR — độ mở miệng', format: (v) => formatNumber(v, 3) },
  perclos: { label: 'PERCLOS — tỷ lệ nhắm mắt', format: (v) => formatPercent(v, 1) },
  yaw: { label: 'Góc quay ngang (yaw)', format: (v) => `${formatNumber(v, 1)}°` },
  pitch: { label: 'Góc cúi / ngửa (pitch)', format: (v) => `${formatNumber(v, 1)}°` },
  roll: { label: 'Góc nghiêng (roll)', format: (v) => `${formatNumber(v, 1)}°` },
  eye_closed_prob: { label: 'Xác suất mắt nhắm', format: (v) => formatPercent(v, 1) },
  yawn_prob: { label: 'Xác suất ngáp', format: (v) => formatPercent(v, 1) },
  yawn_count: { label: 'Số lần ngáp trong cửa sổ', format: (v) => formatNumber(v, 0) },
  phone_prob: { label: 'Xác suất dùng điện thoại', format: (v) => formatPercent(v, 1) },
  smoking_prob: { label: 'Xác suất hút thuốc', format: (v) => formatPercent(v, 1) },
  hands_off_prob: { label: 'Xác suất rời tay khỏi vô lăng', format: (v) => formatPercent(v, 1) },
  drinking_prob: { label: 'Xác suất ăn uống', format: (v) => formatPercent(v, 1) },
  looking_away_prob: { label: 'Xác suất nhìn ra ngoài hướng đường', format: (v) => formatPercent(v, 1) }
}

function metricRows(metrics) {
  if (!metrics || typeof metrics !== 'object') return []
  return Object.entries(metrics).map(([key, value]) => {
    const known = METRIC_LABELS[key]
    let text = '—'
    if (typeof value === 'number') {
      text = known ? known.format(value) : key.endsWith('_prob') ? formatPercent(value, 1) : formatNumber(value, 3)
    } else if (value !== null && value !== undefined) {
      text = String(value)
    }
    return { key, label: known?.label || (key.endsWith('_prob') ? `Xác suất ${key.replace(/_prob$/, '').replace(/_/g, ' ')}` : key), text }
  })
}

function Snapshot({ url, alt }) {
  const [failed, setFailed] = useState(false)
  useEffect(() => setFailed(false), [url])
  if (!url) {
    return (
      <EmptyState
        icon={ImageOff}
        title="Không có khung hình minh chứng"
        description="Thiết bị biên không gửi ảnh kèm sự kiện này."
      />
    )
  }
  if (failed) {
    return (
      <EmptyState
        icon={ImageOff}
        tone="error"
        title="Không tải được ảnh minh chứng"
        description="Tệp ảnh không còn trên máy chủ hoặc đường dẫn không hợp lệ."
      />
    )
  }
  return (
    <a href={url} target="_blank" rel="noreferrer" className="block">
      <img src={url} alt={alt} onError={() => setFailed(true)} className="max-h-[520px] w-full rounded-[6px] border border-line bg-asphalt object-contain" />
    </a>
  )
}

function ReviewForm({ event, onSaved }) {
  const { meta } = useMeta()
  const toast = useToast()
  const [status, setStatus] = useState(event.status === 'new' ? 'acknowledged' : event.status)
  const [note, setNote] = useState(event.note || '')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    setStatus(event.status === 'new' ? 'acknowledged' : event.status)
    setNote(event.note || '')
  }, [event.id, event.status, event.note])

  const save = async (nextStatus = status) => {
    setSaving(true)
    setError('')
    try {
      const updated = await eventsApi.review(event.id, { status: nextStatus, note: note.trim() || null })
      onSaved(updated)
      toast.success('Đã cập nhật xử lý sự kiện', `Trạng thái: ${meta.event_statuses?.[nextStatus] || nextStatus}`)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setSaving(false)
    }
  }

  return (
    <form
      className="flex flex-col gap-4"
      onSubmit={(e) => {
        e.preventDefault()
        save()
      }}
    >
      <fieldset>
        <legend className="mb-1.5 text-[13px] font-medium text-ink">Trạng thái xử lý</legend>
        <div className="grid grid-cols-2 gap-2">
          {Object.entries(meta.event_statuses || {}).map(([value, label]) => (
            <label
              key={value}
              className={`flex h-9 cursor-pointer items-center gap-2 rounded-[6px] border px-3 text-[13px] font-medium ${status === value ? `border-current ${EVENT_STATUS_TONES[value]}` : 'border-line text-ink hover:bg-mist'}`}
            >
              <input type="radio" name="review-status" value={value} checked={status === value} onChange={() => setStatus(value)} className="accent-signal" />
              {label}
            </label>
          ))}
        </div>
      </fieldset>
      <Textarea
        label="Ghi chú"
        maxLength={500}
        rows={3}
        placeholder="Ví dụ: Đã gọi nhắc tài xế dừng nghỉ tại trạm gần nhất."
        value={note}
        hint={`${note.length}/500 ký tự`}
        onChange={(e) => setNote(e.target.value)}
      />
      {error ? <p className="rounded-[6px] bg-red-soft px-3 py-2 text-[13px] text-red">{error}</p> : null}
      <div className="flex flex-wrap gap-2">
        <Button type="submit" loading={saving} disabled={status === 'new' && !note.trim() && event.status === 'new'}>
          Lưu xử lý
        </Button>
        {event.status !== 'resolved' ? (
          <Button variant="secondary" icon={CheckCheck} disabled={saving} onClick={() => save('resolved')}>
            Đánh dấu đã xử lý
          </Button>
        ) : null}
      </div>
    </form>
  )
}

export default function EventDetailPage({ driverMode = false }) {
  const { id } = useParams()
  const navigate = useNavigate()
  const { eventLabel } = useMeta()
  usePageTitle(`Sự kiện #${id}`)
  const result = useAsync(() => eventsApi.get(id), [id])
  const event = result.data
  const [trip, setTrip] = useState(null)
  const listPath = driverMode ? '/cua-toi/su-kien' : '/su-kien'

  useEffect(() => {
    setTrip(null)
    if (!event?.trip_id) return
    tripsApi
      .get(event.trip_id)
      .then(setTrip)
      .catch(() => setTrip(null))
  }, [event?.trip_id])

  if (result.loading && !event) return <LoadingBlock />
  if (result.error && !event) return <ErrorBlock message={result.error} onRetry={result.reload} />
  if (!event) return null

  const metrics = metricRows(event.metrics)
  const tripPath = driverMode ? `/cua-toi/hanh-trinh/${event.trip_id}` : `/hanh-trinh/${event.trip_id}`

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <BackLink label="Danh sách sự kiện" onClick={() => navigate(listPath)} />
          <div className="flex flex-wrap items-center gap-2.5">
            <EventTypeIcon type={event.event_type} level={event.level} size={20} />
            <h2 className="text-[20px] font-semibold text-asphalt">{eventLabel(event.event_type)}</h2>
            <LevelBadge level={event.level} />
            <StatusBadge status={event.status} />
          </div>
          <p className="mt-1 text-[13px] text-slate tabular">Bắt đầu lúc {formatDateTime(event.started_at, true)}</p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex flex-col gap-4 xl:col-span-7">
          <Card title="Khung hình minh chứng">
            <Snapshot url={event.snapshot_url} alt={`Khung hình sự kiện ${eventLabel(event.event_type)}`} />
          </Card>
          {trip ? (
            <Card
              title={`Vị trí trong hành trình #${trip.id}`}
              subtitle={`${formatDateTime(trip.started_at)} — ${trip.ended_at ? formatDateTime(trip.ended_at) : 'đang chạy'}`}
              actions={<TapeLegend />}
            >
              <TripTape
                start={trip.started_at}
                end={trip.ended_at || new Date()}
                events={trip.events || []}
                segments={[{ start: trip.started_at, end: trip.ended_at || new Date() }]}
                eventHref={(item) => (driverMode ? `/cua-toi/su-kien/${item.id}` : `/su-kien/${item.id}`)}
              />
              <Link to={tripPath} className="mt-3 inline-block text-[13px] font-medium text-signal hover:underline">
                Mở chi tiết hành trình
              </Link>
            </Card>
          ) : null}
        </div>

        <div className="flex flex-col gap-4 xl:col-span-5">
          <Card title="Thông tin sự kiện">
            <DetailList
              items={[
                { label: 'Tài xế', value: event.driver ? driverMode ? event.driver.full_name : <Link className="text-signal hover:underline" to={`/tai-xe/${event.driver.id}`}>{event.driver.full_name}</Link> : '—' },
                { label: 'Phương tiện', value: <PlateNumber value={event.vehicle?.plate_number} /> },
                { label: 'Thời lượng', value: <span className="tabular">{formatSeconds(event.duration_seconds)}</span> },
                { label: 'Độ tin cậy', value: <span className="tabular">{formatPercent(event.confidence, 1)}</span> },
                { label: 'Hành trình', value: event.trip_id ? <Link className="text-signal hover:underline" to={tripPath}>#{event.trip_id}</Link> : '—' },
                { label: 'Thiết bị', value: event.device_id ? `#${event.device_id}` : '—' },
                { label: 'Ghi nhận lúc', value: <span className="tabular">{formatDateTime(event.created_at, true)}</span> },
                { label: 'Người xử lý', value: event.reviewed_by ? `${event.reviewed_by.full_name} · ${formatDateTime(event.reviewed_at)}` : 'Chưa xử lý' }
              ]}
            />
            {event.note ? (
              <div className="mt-4 rounded-[6px] border border-line bg-mist px-3 py-2.5">
                <p className="text-[12px] text-slate">Ghi chú</p>
                <p className="mt-0.5 text-[14px] whitespace-pre-line text-ink">{event.note}</p>
              </div>
            ) : null}
          </Card>

          <Card title="Chỉ số tại thời điểm phát hiện" flush>
            {metrics.length === 0 ? (
              <EmptyState compact title="Không có chỉ số đi kèm" />
            ) : (
              <dl className="divide-y divide-line">
                {metrics.map((row) => (
                  <div key={row.key} className="flex items-center justify-between gap-4 px-4 py-2.5 sm:px-5">
                    <dt className="text-[13px] text-slate">{row.label}</dt>
                    <dd className="text-[14px] font-semibold text-ink tabular">{row.text}</dd>
                  </div>
                ))}
              </dl>
            )}
          </Card>

          {!driverMode ? (
            <Card title="Xử lý sự kiện">
              <ReviewForm event={event} onSaved={(updated) => result.setData(updated)} />
            </Card>
          ) : null}
        </div>
      </div>
    </div>
  )
}
