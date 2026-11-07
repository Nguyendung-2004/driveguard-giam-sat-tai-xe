import client, { cleanParams } from './client'

export const tripsApi = {
  list: (params) => client.get('/api/trips', { params: cleanParams(params) }).then((r) => r.data),
  get: (id) => client.get(`/api/trips/${id}`).then((r) => r.data)
}
