import { createPortal } from 'react-dom'
import { CircleCheck, CircleAlert, Info, TriangleAlert, X } from 'lucide-react'

const TONES = {
  success: { border: 'border-l-safe', icon: CircleCheck, iconClass: 'text-safe' },
  error: { border: 'border-l-red', icon: CircleAlert, iconClass: 'text-red' },
  info: { border: 'border-l-signal', icon: Info, iconClass: 'text-signal' },
  danger: { border: 'border-l-red', icon: TriangleAlert, iconClass: 'text-red' }
}

export default function ToastStack({ toasts, onDismiss }) {
  if (typeof document === 'undefined') return null
  return createPortal(
    <div className="pointer-events-none fixed top-4 right-4 z-[60] flex w-[calc(100%-2rem)] max-w-[380px] flex-col gap-2" aria-live="polite">
      {toasts.map((toast) => {
        const tone = TONES[toast.tone] || TONES.info
        const Icon = toast.icon || tone.icon
        return (
          <div
            key={toast.id}
            role={toast.tone === 'danger' || toast.tone === 'error' ? 'alert' : 'status'}
            className={`toast-enter pointer-events-auto flex gap-3 rounded-[8px] border border-l-4 border-line bg-paper px-3.5 py-3 shadow-float ${tone.border}`}
          >
            <Icon size={18} className={`mt-0.5 shrink-0 ${tone.iconClass}`} />
            <div className="min-w-0 flex-1">
              <p className="text-[14px] font-semibold text-asphalt">{toast.title}</p>
              {toast.message ? <div className="mt-0.5 text-[13px] text-slate">{toast.message}</div> : null}
              {toast.action ? <div className="mt-2">{toast.action}</div> : null}
            </div>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              aria-label="Đóng thông báo"
              className="-mt-1 -mr-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] text-slate hover:bg-mist"
            >
              <X size={16} />
            </button>
          </div>
        )
      })}
    </div>,
    document.body
  )
}
