import client from './client'

export const settingsApi = {
  list: () => client.get('/api/settings').then((r) => r.data),
  save: (values) => client.put('/api/settings', { values }).then((r) => r.data),
  reset: () => client.post('/api/settings/reset').then((r) => r.data)
}
