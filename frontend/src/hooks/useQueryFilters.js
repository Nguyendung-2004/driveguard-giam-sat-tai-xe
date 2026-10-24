import { useCallback, useMemo } from 'react'
import { useSearchParams } from 'react-router-dom'

const NUMERIC_KEYS = new Set(['page', 'size'])

export default function useQueryFilters(defaults) {
  const [searchParams, setSearchParams] = useSearchParams()
  const defaultsKey = JSON.stringify(defaults)

  const filters = useMemo(() => {
    const base = JSON.parse(defaultsKey)
    Object.keys(base).forEach((key) => {
      const value = searchParams.get(key)
      if (value !== null) base[key] = NUMERIC_KEYS.has(key) ? Math.max(1, Number(value) || 1) : value
    })
    return base
  }, [searchParams, defaultsKey])

  const setFilters = useCallback(
    (patch) => {
      const base = JSON.parse(defaultsKey)
      const next = { ...filters, ...patch }
      if (!('page' in patch)) next.page = 1
      const params = new URLSearchParams()
      Object.entries(next).forEach(([key, value]) => {
        if (value === '' || value === null || value === undefined) return
        if (String(value) === String(base[key])) return
        params.set(key, String(value))
      })
      setSearchParams(params, { replace: true })
    },
    [filters, defaultsKey, setSearchParams]
  )

  const resetFilters = useCallback(() => setSearchParams(new URLSearchParams(), { replace: true }), [setSearchParams])

  const activeCount = useMemo(() => {
    const base = JSON.parse(defaultsKey)
    return Object.keys(base).filter((key) => !NUMERIC_KEYS.has(key) && String(filters[key] ?? '') !== String(base[key] ?? '')).length
  }, [filters, defaultsKey])

  return [filters, setFilters, resetFilters, activeCount]
}
