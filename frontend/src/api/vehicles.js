import client, { cleanParams } from './client'

export const vehiclesApi = {
  list: (params) => client.get('/api/vehicles', { params: cleanParams(params) }).then((r) => r.data),
  options: () => client.get('/api/vehicles/options').then((r) => r.data),
  get: (id) => client.get(`/api/vehicles/${id}`).then((r) => r.data),
  create: (body) => client.post('/api/vehicles', body).then((r) => r.data),
  update: (id, body) => client.put(`/api/vehicles/${id}`, body).then((r) => r.data),
  remove: (id) => client.delete(`/api/vehicles/${id}`).then((r) => r.data)
}
