import client, { cleanParams } from './client'

export const usersApi = {
  list: (params) => client.get('/api/users', { params: cleanParams(params) }).then((r) => r.data),
  create: (body) => client.post('/api/users', body).then((r) => r.data),
  update: (id, body) => client.put(`/api/users/${id}`, body).then((r) => r.data),
  setStatus: (id, isActive) => client.patch(`/api/users/${id}/status`, { is_active: isActive }).then((r) => r.data)
}
