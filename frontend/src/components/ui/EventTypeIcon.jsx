import { Cigarette, CupSoda, EyeOff, Hand, Moon, ScanFace, Smartphone, TriangleAlert, UserX } from 'lucide-react'
import { useMeta } from '../../context/MetaContext'
import { LEVEL_TONES } from '../../utils/labels'

export const EVENT_ICONS = {
  drowsiness: EyeOff,
  yawning: Moon,
  head_turned: ScanFace,
  phone_usage: Smartphone,
  smoking: Cigarette,
  hands_off_wheel: Hand,
  drinking: CupSoda,
  no_face: UserX
}

export default function EventTypeIcon({ type, size = 16, level, className = '' }) {
  const Icon = EVENT_ICONS[type] || TriangleAlert
  const tone = level ? LEVEL_TONES[level]?.text : 'text-slate'
  return <Icon size={size} strokeWidth={2} className={`shrink-0 ${tone} ${className}`} aria-hidden="true" />
}

export function EventTypeLabel({ type, level, className = '' }) {
  const { eventLabel } = useMeta()
  return (
    <span className={`inline-flex min-w-0 items-center gap-2 ${className}`}>
      <EventTypeIcon type={type} level={level} />
      <span className="truncate">{eventLabel(type)}</span>
    </span>
  )
}
