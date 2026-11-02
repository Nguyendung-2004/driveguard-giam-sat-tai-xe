import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { metaApi } from '../api/meta'

const CACHE_KEY = 'dg_meta'

const EMPTY_META = {
  event_types: {},
  levels: {},
  event_statuses: {},
  roles: {},
  telemetry_states: {}
}

function readCache() {
  try {
    const raw = sessionStorage.getItem(CACHE_KEY)
    return raw ? JSON.parse(raw) : null
  } catch {
    return null
  }
}

function writeCache(meta) {
  try {
    sessionStorage.setItem(CACHE_KEY, JSON.stringify(meta))
  } catch {
    return
  }
}

let pendingRequest = null

const MetaContext = createContext(null)

export function MetaProvider({ children }) {
  const [meta, setMeta] = useState(() => readCache() || EMPTY_META)
  const [loaded, setLoaded] = useState(() => Boolean(readCache()))

  useEffect(() => {
    if (!pendingRequest) pendingRequest = metaApi.get()
    pendingRequest
      .then((data) => {
        const merged = { ...EMPTY_META, ...data }
        setMeta(merged)
        writeCache(merged)
        setLoaded(true)
      })
      .catch(() => {
        pendingRequest = null
      })
  }, [])

  const eventLabel = useCallback((type) => meta.event_types?.[type] || type || '—', [meta])
  const levelLabel = useCallback((level) => meta.levels?.[String(level)] || (level ? `Mức ${level}` : '—'), [meta])
  const statusLabel = useCallback((status) => meta.event_statuses?.[status] || status || '—', [meta])
  const roleLabel = useCallback((role) => meta.roles?.[role] || role || '—', [meta])
  const stateLabel = useCallback(
    (state) => (state === 'offline' ? 'Ngoại tuyến' : meta.telemetry_states?.[state] || state || '—'),
    [meta]
  )

  const value = useMemo(
    () => ({ meta, loaded, eventLabel, levelLabel, statusLabel, roleLabel, stateLabel }),
    [meta, loaded, eventLabel, levelLabel, statusLabel, roleLabel, stateLabel]
  )

  return <MetaContext.Provider value={value}>{children}</MetaContext.Provider>
}

export function useMeta() {
  return useContext(MetaContext)
}
