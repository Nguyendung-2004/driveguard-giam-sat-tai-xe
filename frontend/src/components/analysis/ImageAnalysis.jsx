import { useEffect, useRef, useState } from 'react'
import { CircleCheck, ImageUp, LoaderCircle, TriangleAlert, UserX } from 'lucide-react'
import { analysisApi } from '../../api/analysis'
import { errorMessage } from '../../api/client'
import { formatNumber } from '../../utils/format'
import Button from '../ui/Button'
import EventTypeIcon from '../ui/EventTypeIcon'
import { DetectionList, MetricsGrid, ProbabilityBar, SectionTitle } from './StreamPanel'

const ACCEPT = 'image/jpeg,image/png,image/bmp,image/webp'

const VERDICTS = {
  safe: { label: 'Không phát hiện hành vi nguy hiểm', icon: CircleCheck, tone: 'border-l-safe text-safe' },
  danger: { label: 'Phát hiện hành vi nguy hiểm', icon: TriangleAlert, tone: 'border-l-red text-red' },
  no_face: { label: 'Không thấy khuôn mặt tài xế', icon: UserX, tone: 'border-l-slate text-slate' }
}

const SOURCE_LABELS = {
  model: 'mô hình',
  geometry: 'hình học',
  pose: 'tư thế đầu',
  face_mesh: 'Face Mesh',
  none: 'không có tín hiệu'
}

let nextId = 1

function FindingRow({ finding }) {
  const hasValue = finding.value !== null && finding.value !== undefined
  const isProbability = finding.source === 'model'
  return (
    <li className="flex items-start justify-between gap-3 py-2.5">
      <div className="flex min-w-0 items-start gap-2">
        <EventTypeIcon type={finding.event_type} level={finding.active ? 3 : undefined} className="mt-0.5" />
        <div className="min-w-0">
          <p className={`text-[14px] font-medium ${finding.active ? 'text-red' : 'text-ink'}`}>{finding.label}</p>
          <p className="text-[12px] text-slate tabular">
            {hasValue
              ? `${finding.source === 'pose' ? 'Góc quay ngang' : isProbability ? 'Xác suất' : 'Giá trị'} ${formatNumber(finding.value, finding.source === 'pose' ? 1 : 2)}${finding.source === 'pose' ? '°' : ''}`
              : 'Không đo được'}
            {finding.threshold !== null && finding.threshold !== undefined ? ` · ngưỡng ${formatNumber(finding.threshold, finding.source === 'pose' ? 0 : 2)}${finding.source === 'pose' ? '°' : ''}` : ''}
            {` · ${SOURCE_LABELS[finding.source] || finding.source}`}
          </p>
          {finding.ignored ? <p className="text-[12px] text-amber">Không tính mắt nhắm: {finding.ignored}</p> : null}
        </div>
      </div>
      <span className={`shrink-0 rounded-[4px] px-2 py-0.5 text-[12px] font-semibold ${finding.active ? 'bg-red-soft text-red' : 'bg-mist text-slate'}`}>
        {finding.active ? 'Có' : 'Không'}
      </span>
    </li>
  )
}

function ImageResult({ item }) {
  if (item.status === 'loading') {
    return (
      <div className="flex min-h-[320px] items-center justify-center gap-2 rounded-[8px] border border-line bg-paper text-[13px] text-slate">
        <LoaderCircle size={16} className="animate-spin" />
        Đang phân tích {item.file.name}
      </div>
    )
  }
  if (item.status === 'error') {
    return (
      <div className="rounded-[8px] border border-line border-l-4 border-l-red bg-paper px-4 py-6">
        <p className="text-[14px] font-semibold text-red">Không phân tích được {item.file.name}</p>
        <p className="mt-1 text-[13px] text-slate">{item.error}</p>
      </div>
    )
  }
  const result = item.result
  const verdict = VERDICTS[result.verdict] || VERDICTS.safe
  const VerdictIcon = verdict.icon
  const probabilities = Object.fromEntries(result.findings.filter((f) => f.source === 'model').map((f) => [f.event_type, f]))
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.5fr)_minmax(320px,1fr)]">
      <div className="min-w-0">
        <img src={result.image} alt={`Kết quả phân tích ${item.file.name}`} className="w-full rounded-[8px] border border-line bg-asphalt object-contain" />
        <p className="mt-2 text-[12px] text-slate tabular">
          {item.file.name} · {result.width}×{result.height} px · xử lý {formatNumber(result.latency_ms, 0)} ms · mô hình {result.models.map((m) => `${m.name} ${m.version}`).join(', ')}
        </p>
      </div>
      <div className="flex min-w-0 flex-col gap-4">
        <div className={`flex items-center gap-3 rounded-[8px] border border-line border-l-4 bg-paper px-4 py-3 ${verdict.tone}`}>
          <VerdictIcon size={22} className="shrink-0" />
          <div>
            <p className="text-[16px] font-semibold">{verdict.label}</p>
            <p className="text-[12px] text-slate">Kết luận trên một khung hình, không có xác nhận theo thời gian như camera và video</p>
          </div>
        </div>
        <div>
          <SectionTitle>Kết luận từng hành vi</SectionTitle>
          <ul className="divide-y divide-line rounded-[8px] border border-line bg-paper px-4">
            {result.findings.map((finding) => (
              <FindingRow key={finding.event_type} finding={finding} />
            ))}
          </ul>
        </div>
        <div>
          <SectionTitle>Vật thể phát hiện</SectionTitle>
          <DetectionList detections={result.detections} />
        </div>
        <div>
          <SectionTitle>Xác suất so với ngưỡng</SectionTitle>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {Object.values(probabilities).map((finding) => (
              <ProbabilityBar key={finding.event_type} label={finding.label} value={finding.value} threshold={finding.threshold} />
            ))}
          </div>
        </div>
        <div>
          <SectionTitle>Chỉ số khuôn mặt</SectionTitle>
          <MetricsGrid telemetry={result.metrics} />
        </div>
      </div>
    </div>
  )
}

function Thumbnail({ item, active, onSelect }) {
  const tone = item.status === 'done' ? { safe: 'bg-safe', danger: 'bg-red', no_face: 'bg-offline' }[item.result.verdict] : item.status === 'error' ? 'bg-red' : 'bg-line'
  return (
    <button
      type="button"
      onClick={onSelect}
      className={`relative h-16 w-24 shrink-0 overflow-hidden rounded-[6px] border-2 ${active ? 'border-signal' : 'border-line hover:border-slate'}`}
      aria-label={`Xem kết quả ${item.file.name}`}
      aria-pressed={active}
    >
      <img src={item.preview} alt="" className="h-full w-full object-cover" />
      <span className={`absolute right-1 bottom-1 h-2.5 w-2.5 rounded-full border border-white ${tone}`} aria-hidden="true" />
    </button>
  )
}

export default function ImageAnalysis() {
  const [items, setItems] = useState([])
  const [selectedId, setSelectedId] = useState(null)
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef(null)
  const itemsRef = useRef(items)

  useEffect(() => {
    itemsRef.current = items
  }, [items])

  useEffect(() => () => itemsRef.current.forEach((item) => URL.revokeObjectURL(item.preview)), [])

  const update = (id, patch) => setItems((current) => current.map((item) => (item.id === id ? { ...item, ...patch } : item)))

  const addFiles = async (fileList) => {
    const files = Array.from(fileList || []).filter((file) => file.type.startsWith('image/'))
    if (!files.length) return
    const created = files.map((file) => ({ id: nextId++, file, preview: URL.createObjectURL(file), status: 'loading' }))
    setItems((current) => [...current, ...created])
    setSelectedId(created[0].id)
    for (const item of created) {
      try {
        const result = await analysisApi.image(item.file)
        update(item.id, { status: 'done', result })
      } catch (error) {
        update(item.id, { status: 'error', error: errorMessage(error) })
      }
    }
  }

  const selected = items.find((item) => item.id === selectedId) || null
  const dangerCount = items.filter((item) => item.status === 'done' && item.result.verdict === 'danger').length

  return (
    <div className="flex flex-col gap-4">
      <div
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault()
          setDragging(false)
          addFiles(event.dataTransfer.files)
        }}
        className={`flex flex-col items-center justify-center gap-3 rounded-[8px] border border-dashed px-4 py-8 text-center ${dragging ? 'border-signal bg-signal-soft' : 'border-line bg-paper'}`}
      >
        <ImageUp size={28} className="text-slate" />
        <div>
          <p className="text-[14px] font-medium text-ink">Kéo thả ảnh tài xế vào đây hoặc chọn từ máy</p>
          <p className="text-[12px] text-slate">JPG, PNG, BMP, WEBP, tối đa 15 MB mỗi ảnh, chọn được nhiều ảnh cùng lúc</p>
        </div>
        <Button icon={ImageUp} onClick={() => inputRef.current?.click()}>
          Chọn ảnh
        </Button>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          multiple
          className="hidden"
          data-testid="image-input"
          onChange={(event) => {
            addFiles(event.target.files)
            event.target.value = ''
          }}
        />
      </div>
      {items.length ? (
        <>
          <div className="flex items-center justify-between gap-3">
            <p className="text-[13px] text-slate">
              {items.length} ảnh · {dangerCount} ảnh có hành vi nguy hiểm
            </p>
            <Button variant="ghost" size="sm" onClick={() => {
              items.forEach((item) => URL.revokeObjectURL(item.preview))
              setItems([])
              setSelectedId(null)
            }}>
              Xóa danh sách
            </Button>
          </div>
          <div className="flex gap-2 overflow-x-auto pb-1">
            {items.map((item) => (
              <Thumbnail key={item.id} item={item} active={item.id === selectedId} onSelect={() => setSelectedId(item.id)} />
            ))}
          </div>
        </>
      ) : null}
      {selected ? <ImageResult item={selected} /> : null}
    </div>
  )
}
