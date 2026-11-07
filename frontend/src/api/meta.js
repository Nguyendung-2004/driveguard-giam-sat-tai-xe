import client from './client'

export const metaApi = {
  get: () => client.get('/api/meta').then((r) => r.data),
  health: () => client.get('/api/health').then((r) => r.data)
}
