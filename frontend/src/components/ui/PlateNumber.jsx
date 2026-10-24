export default function PlateNumber({ value, size = 'md', className = '' }) {
  if (!value) return <span className="text-slate">—</span>
  const sizing = size === 'lg' ? 'h-8 px-2.5 text-[15px]' : size === 'sm' ? 'h-5 px-1.5 text-[12px]' : 'h-6 px-2 text-[13px]'
  return (
    <span
      className={`inline-flex items-center rounded-[4px] border border-asphalt bg-paper font-semibold tracking-[0.02em] whitespace-nowrap text-asphalt tabular ${sizing} ${className}`}
    >
      {value}
    </span>
  )
}
