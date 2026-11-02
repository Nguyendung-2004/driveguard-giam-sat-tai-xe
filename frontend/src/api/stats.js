import client from './client'

export const statsApi = {
  overview: () => client.get('/api/stats/overview').then((r) => r.data),
  behavior: (days = 30) => client.get('/api/stats/behavior', { params: { days } }).then((r) => r.data),
  drivers: (days = 30) => client.get('/api/stats/drivers', { params: { days } }).then((r) => r.data)
}
