import { useEffect } from 'react'
import { Link } from 'react-router-dom'
import { MapPinOff } from 'lucide-react'
import logo from '../assets/logo.svg'
import { homePathFor, useAuth } from '../context/AuthContext'

export default function NotFoundPage() {
  const { user } = useAuth()
  useEffect(() => {
    document.title = 'Không tìm thấy trang — DriveGuard'
  }, [])
  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-mist px-4 text-center">
      <img src={logo} alt="" className="mb-8 h-10 w-10" />
      <div className="w-full max-w-[460px] rounded-[8px] border border-line bg-paper px-6 py-10">
        <div className="mx-auto mb-4 flex h-11 w-11 items-center justify-center rounded-[8px] bg-signal-soft text-signal">
          <MapPinOff size={20} />
        </div>
        <p className="text-[28px] leading-none font-semibold text-asphalt tabular">404</p>
        <h1 className="mt-3 text-[20px] font-semibold text-asphalt">Không tìm thấy trang</h1>
        <p className="mt-2 text-[14px] text-slate">
          Đường dẫn không tồn tại hoặc đã được thay đổi. Kiểm tra lại địa chỉ hoặc quay về trang chính.
        </p>
        <Link
          to={homePathFor(user)}
          className="mt-6 inline-flex h-9 items-center rounded-[6px] bg-signal px-4 text-[14px] font-medium text-white hover:bg-asphalt"
        >
          {user ? 'Về trang chính' : 'Đến trang đăng nhập'}
        </Link>
      </div>
    </div>
  )
}
