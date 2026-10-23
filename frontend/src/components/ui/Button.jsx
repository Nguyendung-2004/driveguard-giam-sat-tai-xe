import { LoaderCircle } from 'lucide-react'

const VARIANTS = {
  primary: 'bg-signal text-white border border-signal hover:bg-asphalt hover:border-asphalt',
  secondary: 'bg-paper text-ink border border-line hover:bg-mist',
  danger: 'bg-red text-white border border-red hover:bg-asphalt hover:border-asphalt',
  ghost: 'bg-transparent text-slate border border-transparent hover:bg-mist hover:text-ink',
  link: 'bg-transparent text-signal border border-transparent hover:underline px-0'
}

const SIZES = {
  md: 'h-9 px-3.5 text-[14px] gap-2',
  sm: 'h-8 px-2.5 text-[13px] gap-1.5',
  icon: 'h-9 w-9 justify-center',
  iconSm: 'h-8 w-8 justify-center'
}

export default function Button({
  variant = 'primary',
  size = 'md',
  icon: Icon,
  loading = false,
  className = '',
  children,
  type = 'button',
  disabled,
  ...rest
}) {
  return (
    <button
      type={type}
      disabled={disabled || loading}
      className={`inline-flex shrink-0 items-center whitespace-nowrap rounded-[6px] font-medium transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-55 ${VARIANTS[variant]} ${SIZES[size]} ${className}`}
      {...rest}
    >
      {loading ? <LoaderCircle size={16} className="animate-spin" /> : Icon ? <Icon size={16} strokeWidth={2} /> : null}
      {children}
    </button>
  )
}
