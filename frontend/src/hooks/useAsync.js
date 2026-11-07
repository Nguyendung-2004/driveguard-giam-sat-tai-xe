import { useCallback, useEffect, useRef, useState } from 'react'
import { errorMessage } from '../api/client'

export default function useAsync(loader, deps = []) {
  const [state, setState] = useState({ data: null, loading: true, error: null })
  const requestRef = useRef(0)
  const loaderRef = useRef(loader)
  loaderRef.current = loader

  const run = useCallback((silent = false) => {
    const requestId = ++requestRef.current
    if (!silent) setState((prev) => ({ ...prev, loading: true, error: null }))
    return Promise.resolve()
      .then(() => loaderRef.current())
      .then((data) => {
        if (requestId === requestRef.current) setState({ data, loading: false, error: null })
        return data
      })
      .catch((error) => {
        if (requestId === requestRef.current) {
          setState((prev) => ({ ...prev, loading: false, error: errorMessage(error) }))
        }
        return null
      })
  }, [])

  useEffect(() => {
    run()
  }, deps)

  const setData = useCallback((updater) => {
    setState((prev) => ({ ...prev, data: typeof updater === 'function' ? updater(prev.data) : updater }))
  }, [])

  return { ...state, reload: run, setData }
}
