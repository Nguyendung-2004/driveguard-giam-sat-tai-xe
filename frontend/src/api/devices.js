import client, { cleanParams } from './client'

export const devicesApi = {
  list: (params) => client.get('/api/devices', { params: cleanParams(params) }).then((r) => r.data),
  create: (body) => client.post('/api/devices', body).then((r) => r.data),
  update: (id, body) => client.put(`/api/devices/${id}`, body).then((r) => r.data),
  regenerateKey: (id) => client.post(`/api/devices/${id}/regenerate-key`).then((r) => r.data),
  remove: (id) => client.delete(`/api/devices/${id}`).then((r) => r.data)
}
