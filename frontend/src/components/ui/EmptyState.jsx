import { CircleAlert, Inbox } from 'lucide-react'

export default function EmptyState({ title, description, action, icon: Icon, tone = 'neutral', compact = false }) {
  const FinalIcon = Icon || (tone === 'error' ? CircleAlert : Inbox)
  return (
    <div className={`flex flex-col items-center justify-center px-6 text-center ${compact ? 'py-8' : 'py-14'}`}>
      <div
        className={`mb-3 flex h-10 w-10 items-center justify-center rounded-[8px] border ${tone === 'error' ? 'border-red-soft bg-red-soft text-red' : 'border-line bg-mist text-slate'}`}
      >
        <FinalIcon size={18} />
      </div>
      {title ? <p className="text-[14px] font-semibold text-ink">{title}</p> : null}
      {description ? <p className="mt-1 max-w-md text-[13px] text-slate">{description}</p> : null}
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  )
}
