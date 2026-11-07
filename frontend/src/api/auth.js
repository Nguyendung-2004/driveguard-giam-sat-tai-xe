import client from './client'

export const authApi = {
  login: (email, password) => client.post('/api/auth/login', { email, password }).then((r) => r.data),
  me: () => client.get('/api/auth/me').then((r) => r.data),
  changePassword: (currentPassword, newPassword) =>
    client
      .post('/api/auth/change-password', { current_password: currentPassword, new_password: newPassword })
      .then((r) => r.data)
}
