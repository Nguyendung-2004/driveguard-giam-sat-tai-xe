import { useState } from 'react'
import { Camera, Film, Image } from 'lucide-react'
import CameraAnalysis from '../components/analysis/CameraAnalysis'
import ImageAnalysis from '../components/analysis/ImageAnalysis'
import VideoAnalysis from '../components/analysis/VideoAnalysis'
import { PageHeader } from '../components/ui/Card'
import { usePageTitle } from '../context/PageTitleContext'

const TABS = [
  { key: 'image', label: 'Hình ảnh', icon: Image, component: ImageAnalysis },
  { key: 'video', label: 'Video', icon: Film, component: VideoAnalysis },
  { key: 'camera', label: 'Camera trực tiếp', short: 'Camera', icon: Camera, component: CameraAnalysis }
]

export default function AnalysisPage() {
  usePageTitle('Phân tích thử')
  const [tab, setTab] = useState('image')
  const Active = TABS.find((item) => item.key === tab).component
  return (
    <div>
      <PageHeader
        title="Phân tích thử"
        description="Đưa ảnh, video hoặc camera vào cùng mô hình của thiết bị biên để xem kết quả phát hiện hành vi nguy hiểm"
      />
      <div role="tablist" aria-label="Nguồn phân tích" className="mb-4 grid w-full grid-cols-3 gap-1 rounded-[8px] border border-line bg-paper p-1 sm:inline-flex sm:w-auto">
        {TABS.map((item) => {
          const Icon = item.icon
          const selected = item.key === tab
          return (
            <button
              key={item.key}
              type="button"
              role="tab"
              aria-selected={selected}
              onClick={() => setTab(item.key)}
              className={`inline-flex h-9 min-w-0 items-center justify-center gap-2 rounded-[6px] px-2 text-[14px] font-medium sm:px-3.5 ${selected ? 'bg-signal text-white' : 'text-slate hover:bg-mist hover:text-ink'}`}
            >
              <Icon size={16} className="shrink-0" />
              {item.short ? (
                <>
                  <span className="truncate sm:hidden">{item.short}</span>
                  <span className="hidden sm:inline">{item.label}</span>
                </>
              ) : (
                <span className="truncate">{item.label}</span>
              )}
            </button>
          )
        })}
      </div>
      <Active key={tab} />
    </div>
  )
}
