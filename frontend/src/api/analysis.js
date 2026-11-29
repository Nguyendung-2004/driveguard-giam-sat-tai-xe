import client, { getToken } from './client'

export const analysisApi = {
  image: (file) => {
    const form = new FormData()
    form.append('file', file)
    return client.post('/api/analysis/image', form).then((r) => r.data)
  },
  uploadVideo: (file, onProgress) => {
    const form = new FormData()
    form.append('file', file)
    return client
      .post('/api/analysis/video', form, {
        onUploadProgress: (event) => {
          if (onProgress && event.total) onProgress(event.loaded / event.total)
        }
      })
      .then((r) => r.data)
  }
}

export function analysisSocketUrl() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const token = encodeURIComponent(getToken() || '')
  return `${protocol}//${window.location.host}/ws/analysis?token=${token}`
}

export function openAnalysisSocket(start, { onMessage, onClose }) {
  const socket = new WebSocket(analysisSocketUrl())
  socket.binaryType = 'arraybuffer'
  socket.onopen = () => socket.send(JSON.stringify(start))
  socket.onmessage = (message) => {
    let payload = null
    try {
      payload = JSON.parse(message.data)
    } catch {
      return
    }
    if (payload && onMessage) onMessage(payload)
  }
  socket.onclose = (event) => {
    if (onClose) onClose(event)
  }
  socket.onerror = () => socket.close()
  return socket
}

export function closeReason(event) {
  if (!event) return ''
  if (event.code === 4401) return 'Phiên đăng nhập không hợp lệ, hãy đăng nhập lại'
  if (event.code === 4429) return 'Máy chủ đang chạy đủ phiên phân tích, hãy đóng phiên khác rồi thử lại'
  if (event.code === 4400) return 'Yêu cầu phân tích không hợp lệ'
  if (event.code === 1000 || event.code === 1005) return ''
  return 'Mất kết nối tới máy chủ phân tích. Kiểm tra backend đã chạy ở cổng 8000'
}
