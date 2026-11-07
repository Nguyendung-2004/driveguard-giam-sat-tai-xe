import { useEffect, useRef, useState } from 'react'
import { Search } from 'lucide-react'
import { controlClass } from './ui/Input'

export default function SearchInput({ value, onChange, placeholder = 'Tìm kiếm', className = '', delay = 350 }) {
  const [text, setText] = useState(value || '')
  const timer = useRef(null)
  const latestValue = useRef(value)

  useEffect(() => {
    if (value !== latestValue.current) {
      latestValue.current = value
      setText(value || '')
    }
  }, [value])

  useEffect(() => () => clearTimeout(timer.current), [])

  const update = (next) => {
    setText(next)
    clearTimeout(timer.current)
    timer.current = setTimeout(() => {
      latestValue.current = next
      onChange(next)
    }, delay)
  }

  return (
    <div className={`relative ${className}`}>
      <Search size={16} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-slate" />
      <input
        type="search"
        value={text}
        onChange={(event) => update(event.target.value)}
        placeholder={placeholder}
        aria-label={placeholder}
        className={`${controlClass} pl-9`}
      />
    </div>
  )
}

export function FilterBar({ children, onReset, activeCount = 0 }) {
  return (
    <div className="flex flex-col gap-3 border-b border-line p-4 sm:flex-row sm:flex-wrap sm:items-end">
      {children}
      {onReset && activeCount > 0 ? (
        <button
          type="button"
          onClick={onReset}
          className="h-9 rounded-[6px] px-2 text-[13px] font-medium text-signal hover:bg-signal-soft sm:ml-auto"
        >
          Xóa bộ lọc ({activeCount})
        </button>
      ) : null}
    </div>
  )
}
