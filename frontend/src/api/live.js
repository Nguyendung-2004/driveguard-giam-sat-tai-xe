import client, { getToken } from './client'

export const liveApi = {
  fleet: () => client.get('/api/live/fleet').then((r) => r.data)
}

export function liveSocketUrl() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const token = encodeURIComponent(getToken() || '')
  return `${protocol}//${window.location.host}/ws/live?token=${token}`
}
