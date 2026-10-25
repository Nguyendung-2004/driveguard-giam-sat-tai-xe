import { useEffect, useState } from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router-dom'
import { CircleAlert, Lock, Mail, Radio, ShieldCheck, TriangleAlert } from 'lucide-react'
import logo from '../assets/logo.svg'
import Button from '../components/ui/Button'
import Input from '../components/ui/Input'
import TripTape from '../components/TripTape'
import { homePathFor, useAuth } from '../context/AuthContext'
import { errorMessage } from '../api/client'
import { FullScreenLoading } from '../routes/guards'

function demoTape() {
  const end = new Date()
  end.setMinutes(0, 0, 0)
  const start = new Date(end.getTime() - 24 * 3600000)
  const at = (hours) => new Date(start.getTime() + hours * 3600000).toISOString().slice(0, 19)
  return {
    start,
    end,
    segments: [
      { start: at(1), end: at(7.5) },
      { start: at(12), end: at(19) }
    ],
    events: [
      { id: 1, event_type: 'yawning', level: 1, started_at: at(2.2) },
      { id: 2, event_type: 'drowsiness', level: 2, started_at: at(4.1) },
      { id: 3, event_type: 'drowsiness', level: 3, started_at: at(5.3) },
      { id: 4, event_type: 'phone_usage', level: 2, started_at: at(13.4) },
      { id: 5, event_type: 'head_turned', level: 1, started_at: at(15.8) },
      { id: 6, event_type: 'smoking', level: 1, started_at: at(17.1) }
    ]
  }
}

export default function LoginPage() {
  const { user, ready, login } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [tape] = useState(demoTape)

  useEffect(() => {
    document.title = 'Đăng nhập — DriveGuard'
  }, [])

  const targetFor = (account) => {
    const from = location.state?.from
    const allowed =
      from && !from.startsWith('/dang-nhap') && (account.role === 'driver' ? from.startsWith('/cua-toi') || from === '/ho-so' : !from.startsWith('/cua-toi'))
    return allowed ? from : homePathFor(account)
  }

  if (!ready) return <FullScreenLoading />
  if (user) return <Navigate to={targetFor(user)} replace />

  const submit = async (event) => {
    event.preventDefault()
    setError('')
    if (!email.trim() || !password) {
      setError('Nhập email và mật khẩu để đăng nhập.')
      return
    }
    setSubmitting(true)
    try {
      const loggedIn = await login(email.trim(), password)
      navigate(targetFor(loggedIn), { replace: true })
    } catch (err) {
      setError(errorMessage(err))
      setSubmitting(false)
    }
  }

  return (
    <div className="grid min-h-screen bg-mist lg:grid-cols-[minmax(0,1fr)_520px]">
      <section className="hidden flex-col justify-between bg-asphalt p-10 text-line lg:flex">
        <div className="flex items-center gap-3">
          <img src={logo} alt="" className="h-9 w-9" />
          <span className="text-[18px] font-bold text-white">DriveGuard</span>
        </div>
        <div className="max-w-[560px]">
          <p className="text-[12px] font-semibold tracking-[0.04em] text-offline uppercase">Trung tâm điều hành đội xe</p>
          <h1 className="mt-3 text-[32px] leading-tight font-semibold text-white">
            Phát hiện tài xế buồn ngủ, mất tập trung ngay khi xe đang chạy.
          </h1>
          <p className="mt-4 text-[15px] leading-relaxed text-line">
            Camera trong cabin phân tích khuôn mặt và hành vi tại thiết bị biên, cảnh báo tài xế theo 3 mức và gửi sự kiện kèm khung hình minh chứng về trung tâm.
          </p>
          <div className="mt-8 rounded-[8px] border border-ink bg-ink p-4">
            <div className="mb-3 flex items-center justify-between text-[12px]">
              <span className="font-semibold text-white">Băng hành trình 24 giờ · 51B-123.45</span>
              <span className="text-offline">6 sự kiện</span>
            </div>
            <div className="login-tape">
              <TripTape start={tape.start} end={tape.end} events={tape.events} segments={tape.segments} onEventClick={() => {}} showLabels={false} />
            </div>
          </div>
          <ul className="mt-8 grid grid-cols-3 gap-4 text-[13px]">
            <li className="flex flex-col gap-2">
              <Radio size={18} className="text-white" />
              <span>Giám sát trực tiếp toàn đội xe qua WebSocket</span>
            </li>
            <li className="flex flex-col gap-2">
              <TriangleAlert size={18} className="text-white" />
              <span>Cảnh báo 3 mức với ảnh minh chứng</span>
            </li>
            <li className="flex flex-col gap-2">
              <ShieldCheck size={18} className="text-white" />
              <span>Điểm an toàn và thống kê từng tài xế</span>
            </li>
          </ul>
        </div>
        <p className="text-[12px] text-offline">Hệ thống giám sát hành vi tài xế dựa trên học sâu</p>
      </section>

      <section className="flex items-center justify-center px-4 py-10 sm:px-8">
        <div className="w-full max-w-[400px]">
          <div className="mb-8 flex items-center gap-3 lg:hidden">
            <img src={logo} alt="" className="h-9 w-9" />
            <span className="text-[18px] font-bold text-asphalt">DriveGuard</span>
          </div>
          <div className="rounded-[8px] border border-line bg-paper p-6 sm:p-8">
            <h2 className="text-[20px] font-semibold text-asphalt">Đăng nhập</h2>
            <p className="mt-1 text-[13px] text-slate">Dùng tài khoản do quản trị viên cấp cho bạn.</p>
            {error ? (
              <div role="alert" className="mt-5 flex gap-2 rounded-[6px] border-l-4 border-red bg-red-soft px-3 py-2.5 text-[13px] text-red">
                <CircleAlert size={16} className="mt-0.5 shrink-0" />
                <span>{error}</span>
              </div>
            ) : null}
            <form className="mt-5 flex flex-col gap-4" onSubmit={submit} noValidate>
              <Input
                label="Email"
                type="email"
                name="email"
                autoComplete="username"
                icon={Mail}
                placeholder="ten@driveguard.vn"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
              />
              <Input
                label="Mật khẩu"
                type="password"
                name="password"
                autoComplete="current-password"
                icon={Lock}
                placeholder="Nhập mật khẩu"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
              />
              <Button type="submit" loading={submitting} className="mt-1 w-full justify-center">
                Đăng nhập
              </Button>
            </form>
          </div>
          <p className="mt-4 text-center text-[12px] text-slate">Quên mật khẩu? Liên hệ quản trị viên để được cấp lại.</p>
        </div>
      </section>
    </div>
  )
}
