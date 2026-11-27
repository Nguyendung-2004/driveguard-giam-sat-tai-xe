import { useEffect, useRef, useState } from 'react'
import { Film, Play, Square } from 'lucide-react'
import { analysisApi, closeReason, openAnalysisSocket } from '../../api/analysis'
import { errorMessage } from '../../api/client'
import { useMeta } from '../../context/MetaContext'
import { formatNumber, formatPercent } from '../../utils/format'
import Button from '../ui/Button'
import { EventList, formatClock, playAlertTone, SectionTitle, StreamDetails } from './StreamPanel'

const ACCEPT = 'video/mp4,video/x-msvideo,video/quicktime,video/x-matroska,video/webm,.mp4,.avi,.mov,.mkv,.webm,.m4v'

const SPEEDS = [
  { value: 1, label: 'Tốc độ thật' },
  { value: 2, label: 'Nhanh gấp 2' },
  { value: 0, label: 'Nhanh nhất' }
]

function Summary({ summary }) {
  const { eventLabel } = useMeta()
  const items = [
    ['Thời lượng', `${formatNumber(summary.duration_seconds, 1)} giây`],
    ['Số khung đã xử lý', summary.frames],
    ['Khung thấy mặt', formatPercent(summary.face_rate, 1)],
    ['Xử lý trung bình', `${formatNumber(summary.latency_ms_avg, 0)} ms/khung`],
    ['Cảnh báo tại chỗ', summary.alerts.length],
    ['Sự kiện gửi trung tâm', summary.events.length]
  ]
  return (
    <div className="rounded-[8px] border border-line bg-paper p-4">
      <SectionTitle>Tổng kết video</SectionTitle>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3">
        {items.map(([label, value]) => (
          <div key={label}>
            <dt className="text-[12px] text-slate">{label}</dt>
            <dd className="tabular text-[16px] font-semibold text-ink">{value}</dd>
          </div>
        ))}
      </dl>
      {summary.event_counts.length ? (
        <ul className="mt-4 flex flex-wrap gap-1.5">
          {summary.event_counts.map((row) => (
            <li key={`${row.event_type}-${row.level}`} className="rounded-[6px] border border-line bg-mist px-2 py-1 text-[12px] text-ink">
              {eventLabel(row.event_type)} M{row.level}: <span className="font-semibold tabular">{row.count}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}

export default function VideoAnalysis() {
  const [file, setFile] = useState(null)
  const [speed, setSpeed] = useState(1)
  const [phase, setPhase] = useState('idle')
  const [uploadProgress, setUploadProgress] = useState(0)
  const [progress, setProgress] = useState(0)
  const [frame, setFrame] = useState(null)
  const [image, setImage] = useState(null)
  const [events, setEvents] = useState([])
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState('')
  const socketRef = useRef(null)
  const inputRef = useRef(null)

  useEffect(() => () => socketRef.current?.close(), [])

  const start = async () => {
    if (!file) return
    setError('')
    setSummary(null)
    setEvents([])
    setFrame(null)
    setImage(null)
    setProgress(0)
    setUploadProgress(0)
    setPhase('uploading')
    let info = null
    try {
      info = await analysisApi.uploadVideo(file, setUploadProgress)
    } catch (uploadError) {
      setError(errorMessage(uploadError))
      setPhase('idle')
      return
    }
    setPhase('running')
    let finished = false
    socketRef.current = openAnalysisSocket(
      { mode: 'video', video_id: info.video_id, speed },
      {
        onMessage: (payload) => {
          if (payload.type === 'frame') {
            setFrame(payload)
            if (payload.image) setImage(payload.image)
            if (payload.progress !== null && payload.progress !== undefined) setProgress(payload.progress)
            if (payload.events?.length) setEvents((current) => [...current, ...payload.events])
            payload.alerts?.forEach((alert) => playAlertTone(alert.level))
          } else if (payload.type === 'done') {
            finished = true
            if (payload.events?.length) setEvents((current) => [...current, ...payload.events])
            setSummary(payload.summary)
            setProgress(1)
          } else if (payload.type === 'error') {
            setError(payload.message)
          }
        },
        onClose: (event) => {
          socketRef.current = null
          if (!finished) {
            const reason = closeReason(event)
            if (reason) setError(reason)
          }
          setPhase('idle')
        }
      }
    )
  }

  const stop = () => {
    const socket = socketRef.current
    if (socket && socket.readyState === WebSocket.OPEN) socket.send('stop')
  }

  const running = phase === 'uploading' || phase === 'running'

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 rounded-[8px] border border-line bg-paper p-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="min-w-0">
          <p className="text-[14px] font-medium text-ink">Chọn video quay tài xế</p>
          <p className="text-[12px] text-slate">MP4, AVI, MOV, MKV, WEBM, tối đa 300 MB. Video chạy qua đúng pipeline của thiết bị biên: hiệu chỉnh, cửa sổ trượt, cảnh báo 3 mức</p>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <Button variant="secondary" icon={Film} disabled={running} onClick={() => inputRef.current?.click()}>
              {file ? 'Đổi video' : 'Chọn video'}
            </Button>
            <span className="min-w-0 truncate text-[13px] text-ink">{file ? `${file.name} · ${formatNumber(file.size / 1048576, 1)} MB` : 'Chưa chọn video'}</span>
            <input
              ref={inputRef}
              type="file"
              accept={ACCEPT}
              className="hidden"
              data-testid="video-input"
              onChange={(event) => {
                setFile(event.target.files?.[0] || null)
                event.target.value = ''
              }}
            />
          </div>
        </div>
        <div className="flex flex-wrap items-end gap-2">
          <label className="flex flex-col gap-1 text-[12px] text-slate">
            Tốc độ phát
            <select
              value={speed}
              disabled={running}
              onChange={(event) => setSpeed(Number(event.target.value))}
              className="h-9 rounded-[6px] border border-line bg-paper px-2.5 text-[14px] text-ink"
            >
              {SPEEDS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          {running ? (
            <Button variant="danger" icon={Square} onClick={stop} disabled={phase === 'uploading'}>
              Dừng
            </Button>
          ) : (
            <Button icon={Play} onClick={start} disabled={!file}>
              Phân tích video
            </Button>
          )}
        </div>
      </div>
      {error ? <p className="rounded-[8px] border border-line border-l-4 border-l-red bg-paper px-4 py-3 text-[13px] text-red">{error}</p> : null}
      {phase === 'uploading' ? (
        <div className="rounded-[8px] border border-line bg-paper p-4">
          <p className="text-[13px] text-slate">Đang tải video lên máy chủ {formatPercent(uploadProgress)}</p>
          <div className="mt-2 h-1.5 rounded-[3px] bg-mist">
            <div className="h-1.5 rounded-[3px] bg-signal" style={{ width: `${uploadProgress * 100}%` }} />
          </div>
        </div>
      ) : null}
      {image || summary ? (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.6fr)_minmax(320px,1fr)]">
          <div className="flex min-w-0 flex-col gap-3">
            {image ? <img src={image} alt="Khung video đang phân tích" className="w-full rounded-[8px] border border-line bg-asphalt object-contain" /> : null}
            <div>
              <div className="flex justify-between text-[12px] text-slate tabular">
                <span>{formatClock(frame?.timestamp)}</span>
                <span>{formatPercent(progress)}</span>
              </div>
              <div className="mt-1 h-1.5 rounded-[3px] bg-mist">
                <div className="h-1.5 rounded-[3px] bg-signal" style={{ width: `${progress * 100}%` }} />
              </div>
            </div>
            {summary ? <Summary summary={summary} /> : null}
          </div>
          {summary ? (
            <div className="min-w-0">
              <SectionTitle>Sự kiện đã xác nhận ({events.length})</SectionTitle>
              <EventList events={events} emptyText="Video không có sự kiện nguy hiểm nào được xác nhận" />
            </div>
          ) : (
            <StreamDetails frame={frame} events={events} />
          )}
        </div>
      ) : null}
    </div>
  )
}
