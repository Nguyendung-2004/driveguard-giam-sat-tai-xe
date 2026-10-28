import client, { cleanParams } from './client'

export const eventsApi = {
  list: (params) => client.get('/api/events', { params: cleanParams(params) }).then((r) => r.data),
  get: (id) => client.get(`/api/events/${id}`).then((r) => r.data),
  review: (id, body) => client.patch(`/api/events/${id}/review`, body).then((r) => r.data)
}
