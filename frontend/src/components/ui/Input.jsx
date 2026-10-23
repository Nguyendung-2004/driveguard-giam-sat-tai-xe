import { forwardRef, useId } from 'react'

export const controlClass =
  'h-9 w-full rounded-[6px] border border-line bg-paper px-3 text-[14px] text-ink placeholder:text-offline transition-colors hover:border-slate focus:border-signal focus:outline-2 focus:outline-offset-2 focus:outline-signal disabled:bg-mist disabled:text-slate'

export function Field({ label, htmlFor, error, hint, required, className = '', children }) {
  return (
    <div className={`flex min-w-0 flex-col gap-1.5 ${className}`}>
      {label ? (
        <label htmlFor={htmlFor} className="text-[13px] font-medium text-ink">
          {label}
          {required ? <span className="ml-0.5 text-red">*</span> : null}
        </label>
      ) : null}
      {children}
      {error ? <p className="text-[12px] text-red">{error}</p> : hint ? <p className="text-[12px] text-slate">{hint}</p> : null}
    </div>
  )
}

const Input = forwardRef(function Input({ label, error, hint, required, className = '', fieldClassName = '', icon: Icon, id, ...rest }, ref) {
  const autoId = useId()
  const inputId = id || autoId
  const control = (
    <div className="relative">
      {Icon ? <Icon size={16} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-slate" /> : null}
      <input
        ref={ref}
        id={inputId}
        required={required}
        className={`${controlClass} ${Icon ? 'pl-9' : ''} ${error ? 'border-red' : ''} ${className}`}
        {...rest}
      />
    </div>
  )
  if (!label && !error && !hint) return <div className={fieldClassName}>{control}</div>
  return (
    <Field label={label} htmlFor={inputId} error={error} hint={hint} required={required} className={fieldClassName}>
      {control}
    </Field>
  )
})

export function Textarea({ label, error, hint, required, className = '', fieldClassName = '', id, rows = 3, ...rest }) {
  const autoId = useId()
  const inputId = id || autoId
  return (
    <Field label={label} htmlFor={inputId} error={error} hint={hint} required={required} className={fieldClassName}>
      <textarea
        id={inputId}
        rows={rows}
        required={required}
        className={`w-full rounded-[6px] border border-line bg-paper px-3 py-2 text-[14px] text-ink placeholder:text-offline hover:border-slate focus:border-signal focus:outline-2 focus:outline-offset-2 focus:outline-signal ${className}`}
        {...rest}
      />
    </Field>
  )
}

export function Checkbox({ label, hint, className = '', ...rest }) {
  return (
    <label className={`flex cursor-pointer items-start gap-2.5 text-[14px] text-ink ${className}`}>
      <input type="checkbox" className="mt-0.5 h-4 w-4 accent-signal" {...rest} />
      <span className="flex flex-col">
        <span>{label}</span>
        {hint ? <span className="text-[12px] text-slate">{hint}</span> : null}
      </span>
    </label>
  )
}

export default Input
