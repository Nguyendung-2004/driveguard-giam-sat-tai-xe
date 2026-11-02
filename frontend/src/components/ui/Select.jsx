import { useId } from 'react'
import { ChevronDown } from 'lucide-react'
import { Field, controlClass } from './Input'

export default function Select({
  label,
  error,
  hint,
  required,
  options = [],
  placeholder,
  className = '',
  fieldClassName = '',
  id,
  ...rest
}) {
  const autoId = useId()
  const selectId = id || autoId
  const control = (
    <div className="relative">
      <select
        id={selectId}
        required={required}
        className={`${controlClass} cursor-pointer appearance-none pr-9 ${error ? 'border-red' : ''} ${className}`}
        {...rest}
      >
        {placeholder !== undefined ? <option value="">{placeholder}</option> : null}
        {options.map((option) => (
          <option key={String(option.value)} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
      <ChevronDown size={16} className="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2 text-slate" />
    </div>
  )
  if (!label && !error && !hint) return <div className={fieldClassName}>{control}</div>
  return (
    <Field label={label} htmlFor={selectId} error={error} hint={hint} required={required} className={fieldClassName}>
      {control}
    </Field>
  )
}

export function toOptions(map) {
  return Object.entries(map || {}).map(([value, label]) => ({ value, label }))
}
