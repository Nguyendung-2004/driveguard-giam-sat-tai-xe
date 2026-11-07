import axios from 'axios'

export const TOKEN_KEY = 'dg_token'

export function getToken() {
  try {
    return localStorage.getItem(TOKEN_KEY)
  } catch {
    return null
  }
}

export function setToken(token) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token)
    else localStorage.removeItem(TOKEN_KEY)
  } catch {
    return
  }
}

const client = axios.create({ baseURL: '' })

client.interceptors.request.use((config) => {
  const token = getToken()
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

client.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error.response?.status
    const url = error.config?.url || ''
    if (status === 401 && !url.includes('/api/auth/login')) {
      setToken(null)
      if (window.location.pathname !== '/dang-nhap') {
        window.location.assign('/dang-nhap')
      }
    }
    return Promise.reject(error)
  }
)

export function cleanParams(params = {}) {
  const result = {}
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') result[key] = value
  })
  return result
}

export function errorMessage(error, fallback = 'Không thể kết nối máy chủ. Kiểm tra backend đã chạy ở cổng 8000.') {
  const detail = error?.response?.data?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail) && detail.length) {
    const first = detail[0]
    const field = Array.isArray(first.loc) ? first.loc[first.loc.length - 1] : ''
    return field ? `Dữ liệu không hợp lệ ở trường "${field}".` : 'Dữ liệu gửi lên không hợp lệ.'
  }
  if (error?.response?.status === 403) return 'Bạn không có quyền thực hiện thao tác này.'
  if (error?.response?.status === 404) return 'Không tìm thấy dữ liệu yêu cầu.'
  if (error?.response?.status >= 500) return 'Máy chủ gặp lỗi khi xử lý yêu cầu. Thử lại sau ít phút.'
  return fallback
}

export default client
