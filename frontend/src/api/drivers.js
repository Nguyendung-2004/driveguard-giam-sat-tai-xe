import client, { cleanParams } from './client'

export const driversApi = {
  list: (params) => client.get('/api/drivers', { params: cleanParams(params) }).then((r) => r.data),
  options: () => client.get('/api/drivers/options').then((r) => r.data),
  get: (id) => client.get(`/api/drivers/${id}`).then((r) => r.data),
  create: (body) => client.post('/api/drivers', body).then((r) => r.data),
  update: (id, body) => client.put(`/api/drivers/${id}`, body).then((r) => r.data),
  remove: (id) => client.delete(`/api/drivers/${id}`).then((r) => r.data),
  stats: (id, days = 30) => client.get(`/api/drivers/${id}/stats`, { params: { days } }).then((r) => r.data)
}
