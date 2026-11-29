import { useEffect, useRef, useState } from 'react'
import { Camera, Square, Volume2, VolumeX } from 'lucide-react'
import { closeReason, openAnalysisSocket } from '../../api/analysis'
import Button from '../ui/Button'
import { EventList, playAlertTone, SectionTitle, StreamDetails } from './StreamPanel'

const MAX_FPS = 15
const CAPTURE_WIDTH = 640
const JPEG_QUALITY = 0.75

function cameraError(error) {
  if (!navigator.mediaDevices?.getUserMedia) return 'Trình duyệt không hỗ trợ camera. Hãy mở trang qua http://localhost hoặc https'
  if (error?.name === 'NotAllowedError') return 'Chưa cho phép truy cập camera. Bấm biểu tượng camera trên thanh địa chỉ để cho phép rồi thử lại'
  if (error?.name === 'NotFoundError') return 'Không tìm thấy camera nào trên máy'
  if (error?.name === 'NotReadableError') return 'Camera đang được ứng dụng khác sử dụng'
  return 'Không mở được camera'
}

export default function CameraAnalysis() {
  const [phase, setPhase] = useState('idle')
  const [frame, setFrame] = useState(null)
  const [image, setImage] = useState(null)
  const [events, setEvents] = useState([])
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState('')
  const [sound, setSound] = useState(true)
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const socketRef = useRef(null)
  const loopRef = useRef({ busy: false, lastSent: 0, timer: null })
  const soundRef = useRef(sound)

  useEffect(() => {
    soundRef.current = sound
  }, [sound])

  const releaseCamera = () => {
    if (loopRef.current.timer) clearTimeout(loopRef.current.timer)
    loopRef.current = { busy: false, lastSent: 0, timer: null }
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
  }

  useEffect(
    () => () => {
      releaseCamera()
      socketRef.current?.close()
    },
    []
  )

  const sendFrame = () => {
    const socket = socketRef.current
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!socket || socket.readyState !== WebSocket.OPEN || !video || !canvas || !video.videoWidth) return
    if (loopRef.current.busy) return
    const wait = 1000 / MAX_FPS - (performance.now() - loopRef.current.lastSent)
    if (wait > 0) {
      loopRef.current.timer = setTimeout(sendFrame, wait)
      return
    }
    const scale = Math.min(1, CAPTURE_WIDTH / video.videoWidth)
    canvas.width = Math.round(video.videoWidth * scale)
    canvas.height = Math.round(video.videoHeight * scale)
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height)
    loopRef.current.busy = true
    loopRef.current.lastSent = performance.now()
    canvas.toBlob(
      (blob) => {
        if (!blob || socket.readyState !== WebSocket.OPEN) {
          loopRef.current.busy = false
          return
        }
        socket.send(blob)
      },
      'image/jpeg',
      JPEG_QUALITY
    )
  }

  const start = async () => {
    setError('')
    setSummary(null)
    setEvents([])
    setFrame(null)
    setImage(null)
    setPhase('starting')
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
    } catch (cameraFailure) {
      setError(cameraError(cameraFailure))
      setPhase('idle')
      return
    }
    const video = videoRef.current
    video.srcObject = streamRef.current
    await video.play().catch(() => undefined)
    let finished = false
    socketRef.current = openAnalysisSocket(
      { mode: 'camera' },
      {
        onMessage: (payload) => {
          if (payload.type === 'ready') {
            setPhase('running')
            sendFrame()
          } else if (payload.type === 'frame') {
            loopRef.current.busy = false
            setFrame(payload)
            if (payload.image) setImage(payload.image)
            if (payload.events?.length) setEvents((current) => [...current, ...payload.events])
            if (soundRef.current) payload.alerts?.forEach((alert) => playAlertTone(alert.level))
            sendFrame()
          } else if (payload.type === 'done') {
            finished = true
            if (payload.events?.length) setEvents((current) => [...current, ...payload.events])
            setSummary(payload.summary)
          } else if (payload.type === 'error') {
            loopRef.current.busy = false
            setError(payload.message)
            sendFrame()
          }
        },
        onClose: (event) => {
          socketRef.current = null
          releaseCamera()
          if (!finished) {
            const reason = closeReason(event)
            if (reason) setError(reason)
          }
          setPhase('idle')
        }
      }
    )
  }

  const stop = () => {
    const socket = socketRef.current
    releaseCamera()
    if (socket && socket.readyState === WebSocket.OPEN) socket.send('stop')
    else setPhase('idle')
  }

  const running = phase === 'starting' || phase === 'running'

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 rounded-[8px] border border-line bg-paper p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <p className="text-[14px] font-medium text-ink">Camera trực tiếp từ trình duyệt</p>
          <p className="text-[12px] text-slate">Đặt camera trước mặt, nhìn thẳng 3 giây đầu để hiệu chỉnh. Khung hình gửi về máy chủ phân tích, tối đa {MAX_FPS} khung/giây</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="ghost" size="icon" icon={sound ? Volume2 : VolumeX} onClick={() => setSound((value) => !value)} aria-label={sound ? 'Tắt âm cảnh báo' : 'Bật âm cảnh báo'} title={sound ? 'Tắt âm cảnh báo' : 'Bật âm cảnh báo'} />
          {running ? (
            <Button variant="danger" icon={Square} onClick={stop}>
              Dừng camera
            </Button>
          ) : (
            <Button icon={Camera} onClick={start}>
              Mở camera
            </Button>
          )}
        </div>
      </div>
      {error ? <p className="rounded-[8px] border border-line border-l-4 border-l-red bg-paper px-4 py-3 text-[13px] text-red">{error}</p> : null}
      <video ref={videoRef} muted playsInline className="hidden" />
      <canvas ref={canvasRef} className="hidden" />
      {running || image || summary ? (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.6fr)_minmax(320px,1fr)]">
          <div className="min-w-0">
            {image ? (
              <img src={image} alt="Khung camera đang phân tích" className="w-full rounded-[8px] border border-line bg-asphalt object-contain" />
            ) : (
              <div className="flex aspect-video items-center justify-center rounded-[8px] border border-line bg-asphalt text-[13px] text-offline">
                {phase === 'starting' ? 'Đang mở camera và nạp mô hình' : 'Chưa có khung hình'}
              </div>
            )}
          </div>
          {summary ? (
            <div className="min-w-0">
              <SectionTitle>Sự kiện trong phiên ({events.length})</SectionTitle>
              <EventList events={events} emptyText="Phiên camera không có sự kiện nguy hiểm nào được xác nhận" />
            </div>
          ) : (
            <StreamDetails frame={frame} events={events} />
          )}
        </div>
      ) : null}
    </div>
  )
}
