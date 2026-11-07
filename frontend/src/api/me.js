import client, { cleanParams } from './client'

export const meApi = {
  summary: () => client.get('/api/me/summary').then((r) => r.data),
  trips: (params) => client.get('/api/me/trips', { params: cleanParams(params) }).then((r) => r.data),
  events: (params) => client.get('/api/me/events', { params: cleanParams(params) }).then((r) => r.data)
}
