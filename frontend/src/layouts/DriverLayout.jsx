import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import { Gauge, LogOut, Route, TriangleAlert, UserRound } from 'lucide-react'
import logo from '../assets/logo.svg'
import { useAuth } from '../context/AuthContext'
import { PageTitleProvider, useCurrentPageTitle } from '../context/PageTitleContext'
import { initials } from './ManagerLayout'

const TABS = [
  { to: '/cua-toi', label: 'Tổng quan của tôi', icon: Gauge, end: true },
  { to: '/cua-toi/hanh-trinh', label: 'Hành trình', icon: Route },
  { to: '/cua-toi/su-kien', label: 'Sự kiện', icon: TriangleAlert },
  { to: '/ho-so', label: 'Hồ sơ', icon: UserRound }
]

function DriverShell() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()
  const title = useCurrentPageTitle()
  return (
    <div className="min-h-screen bg-mist">
      <header className="sticky top-0 z-30 bg-asphalt">
        <div className="mx-auto flex h-14 max-w-[1200px] items-center gap-3 px-4 sm:px-6">
          <img src={logo} alt="" className="h-8 w-8" />
          <div className="flex min-w-0 flex-col">
            <span className="text-[16px] leading-5 font-bold text-white">DriveGuard</span>
            <span className="text-[12px] leading-4 text-offline">Cổng tài xế</span>
          </div>
          <nav className="ml-6 hidden h-14 items-stretch gap-1 md:flex" aria-label="Điều hướng cổng tài xế">
            {TABS.map((tab) => (
              <NavLink
                key={tab.to}
                to={tab.to}
                end={tab.end}
                className={({ isActive }) =>
                  `flex items-center gap-2 border-b-2 px-3 text-[14px] font-medium ${isActive ? 'border-signal text-white' : 'border-transparent text-line hover:text-white'}`
                }
              >
                <tab.icon size={18} />
                {tab.label}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2.5">
            <span className="hidden text-right sm:block">
              <span className="block text-[13px] leading-4 font-semibold text-white">{user?.full_name}</span>
              <span className="block text-[12px] leading-4 text-offline">Tài xế</span>
            </span>
            <span className="flex h-8 w-8 items-center justify-center rounded-[6px] bg-ink text-[12px] font-semibold text-white">
              {initials(user?.full_name)}
            </span>
            <button
              type="button"
              aria-label="Đăng xuất"
              title="Đăng xuất"
              onClick={() => {
                logout()
                navigate('/dang-nhap', { replace: true })
              }}
              className="flex h-9 w-9 items-center justify-center rounded-[6px] text-line hover:bg-ink hover:text-white"
            >
              <LogOut size={18} />
            </button>
          </div>
        </div>
        <nav className="flex overflow-x-auto border-t border-ink px-2 md:hidden" aria-label="Điều hướng cổng tài xế">
          {TABS.map((tab) => (
            <NavLink
              key={tab.to}
              to={tab.to}
              end={tab.end}
              className={({ isActive }) =>
                `flex h-11 shrink-0 items-center gap-1.5 border-b-2 px-3 text-[13px] font-medium ${isActive ? 'border-signal text-white' : 'border-transparent text-line'}`
              }
            >
              <tab.icon size={16} />
              {tab.label}
            </NavLink>
          ))}
        </nav>
      </header>
      <main className="mx-auto max-w-[1200px] p-4 sm:p-6">
        <h1 className="mb-4 text-[20px] font-semibold text-asphalt">{title}</h1>
        <Outlet />
      </main>
    </div>
  )
}

export default function DriverLayout() {
  return (
    <PageTitleProvider>
      <DriverShell />
    </PageTitleProvider>
  )
}
