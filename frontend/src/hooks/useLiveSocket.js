import { useEffect, useRef, useState } from 'react'
import { liveSocketUrl } from '../api/live'
import { getToken } from '../api/client'

export default function useLiveSocket(onMessage, { enabled = true } = {}) {
  const [status, setStatus] = useState('connecting')
  const handlerRef = useRef(onMessage)

  useEffect(() => {
    handlerRef.current = onMessage
  }, [onMessage])

  useEffect(() => {
    if (!enabled || !getToken()) {
      setStatus('closed')
      return undefined
    }
    let socket = null
    let pingTimer = null
    let retryTimer = null
    let attempts = 0
    let disposed = false

    const clearTimers = () => {
      if (pingTimer) clearInterval(pingTimer)
      if (retryTimer) clearTimeout(retryTimer)
      pingTimer = null
      retryTimer = null
    }

    const connect = () => {
      if (disposed) return
      setStatus(attempts === 0 ? 'connecting' : 'reconnecting')
      try {
        socket = new WebSocket(liveSocketUrl())
      } catch {
        scheduleRetry()
        return
      }
      socket.onopen = () => {
        attempts = 0
        setStatus('open')
        pingTimer = setInterval(() => {
          if (socket && socket.readyState === WebSocket.OPEN) socket.send('ping')
        }, 25000)
      }
      socket.onmessage = (message) => {
        let payload = null
        try {
          payload = JSON.parse(message.data)
        } catch {
          return
        }
        if (!payload || payload.type === 'pong') return
        if (handlerRef.current) handlerRef.current(payload)
      }
      socket.onclose = (closeEvent) => {
        if (pingTimer) clearInterval(pingTimer)
        pingTimer = null
        if (disposed) return
        if (closeEvent.code === 4401) {
          setStatus('unauthorized')
          return
        }
        scheduleRetry()
      }
      socket.onerror = () => {
        if (socket) socket.close()
      }
    }

    const scheduleRetry = () => {
      if (disposed) return
      attempts += 1
      setStatus('reconnecting')
      const delay = Math.min(15000, 1000 * 2 ** Math.min(attempts - 1, 4))
      retryTimer = setTimeout(connect, delay)
    }

    connect()

    return () => {
      disposed = true
      clearTimers()
      if (socket) {
        socket.onclose = null
        socket.onerror = null
        socket.onmessage = null
        socket.close()
      }
    }
  }, [enabled])

  return status
}
