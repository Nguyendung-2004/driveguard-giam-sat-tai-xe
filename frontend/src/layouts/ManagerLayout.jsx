import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import {
  Bus,
  ChartColumn,
  Cpu,
  IdCard,
  LayoutDashboard,
  LogOut,
  Menu,
  Radio,
  Route,
  ScanSearch,
  Search,
  SlidersHorizontal,
  TriangleAlert,
  UserRound,
  Users,
  X
} from 'lucide-react'
import logo from '../assets/logo.svg'
import { useAuth } from '../context/AuthContext'
import { useMeta } from '../context/MetaContext'
import { PageTitleProvider, useCurrentPageTitle } from '../context/PageTitleContext'

const NAV_GROUPS = [
  {
    title: 'Điều hành',
    items: [
      { to: '/tong-quan', label: 'Tổng quan', icon: LayoutDashboard },
      { to: '/giam-sat', label: 'Giám sát trực tiếp', icon: Radio },
      { to: '/su-kien', label: 'Sự kiện', icon: TriangleAlert },
      { to: '/hanh-trinh', label: 'Hành trình', icon: Route }
    ]
  },
  {
    title: 'Đội xe',
    items: [
      { to: '/tai-xe', label: 'Tài xế', icon: IdCard },
      { to: '/phuong-tien', label: 'Phương tiện', icon: Bus },
      { to: '/thiet-bi', label: 'Thiết bị biên', icon: Cpu }
    ]
  },
  {
    title: 'Phân tích',
    items: [
      { to: '/thong-ke', label: 'Thống kê', icon: ChartColumn },
      { to: '/phan-tich', label: 'Phân tích thử', icon: ScanSearch }
    ]
  },
  {
    title: 'Hệ thống',
    adminOnly: true,
    items: [
      { to: '/nguoi-dung', label: 'Người dùng', icon: Users },
      { to: '/cai-dat', label: 'Cấu hình ngưỡng', icon: SlidersHorizontal }
    ]
  }
]

export function initials(name = '') {
  const parts = name.trim().split(/\s+/).filter(Boolean)
  if (!parts.length) return '?'
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase()
  return (parts[parts.length - 2][0] + parts[parts.length - 1][0]).toUpperCase()
}

function Sidebar({ onNavigate }) {
  const { user, isAdmin, logout } = useAuth()
  const { roleLabel } = useMeta()
  const navigate = useNavigate()
  return (
    <div className="flex h-full flex-col bg-asphalt text-line">
      <div className="flex h-14 shrink-0 items-center gap-2.5 border-b border-ink px-5">
        <img src={logo} alt="" className="h-8 w-8" />
        <span className="text-[16px] font-bold text-white">DriveGuard</span>
      </div>
      <nav className="flex-1 overflow-y-auto px-3 py-4" aria-label="Điều hướng chính">
        {NAV_GROUPS.filter((group) => !group.adminOnly || isAdmin).map((group) => (
          <div key={group.title} className="mb-5">
            <p className="mb-1.5 px-2 text-[12px] font-semibold tracking-[0.04em] text-offline uppercase">{group.title}</p>
            <ul className="flex flex-col gap-0.5">
              {group.items.map((item) => (
                <li key={item.to}>
                  <NavLink
                    to={item.to}
                    onClick={onNavigate}
                    className={({ isActive }) =>
                      `flex h-9 items-center gap-3 rounded-[6px] px-2.5 text-[14px] font-medium transition-colors ${isActive ? 'bg-signal text-white' : 'text-line hover:bg-ink hover:text-white'}`
                    }
                  >
                    <item.icon size={18} strokeWidth={2} />
                    {item.label}
                  </NavLink>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </nav>
      <div className="shrink-0 border-t border-ink p-3">
        <div className="flex items-center gap-2.5 px-2 py-1.5">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-[6px] bg-ink text-[12px] font-semibold text-white">
            {initials(user?.full_name)}
          </span>
          <div className="min-w-0">
            <p className="truncate text-[13px] font-semibold text-white">{user?.full_name}</p>
            <p className="truncate text-[12px] text-offline">{roleLabel(user?.role)}</p>
          </div>
        </div>
        <div className="mt-1 grid grid-cols-2 gap-1">
          <NavLink
            to="/ho-so"
            onClick={onNavigate}
            className={({ isActive }) =>
              `flex h-8 items-center justify-center gap-1.5 rounded-[6px] text-[13px] ${isActive ? 'bg-signal text-white' : 'text-line hover:bg-ink hover:text-white'}`
            }
          >
            <UserRound size={16} />
            Hồ sơ
          </NavLink>
          <button
            type="button"
            onClick={() => {
              logout()
              navigate('/dang-nhap', { replace: true })
            }}
            className="flex h-8 items-center justify-center gap-1.5 rounded-[6px] text-[13px] text-line hover:bg-ink hover:text-white"
          >
            <LogOut size={16} />
            Đăng xuất
          </button>
        </div>
      </div>
    </div>
  )
}

function TopBar({ onOpenMenu }) {
  const title = useCurrentPageTitle()
  const { user } = useAuth()
  const { roleLabel } = useMeta()
  const navigate = useNavigate()
  const [query, setQuery] = useState('')

  const submit = (event) => {
    event.preventDefault()
    const text = query.trim()
    if (!text) return
    const looksLikePlate = /^\d{2}[A-Za-z]/.test(text)
    navigate(`${looksLikePlate ? '/phuong-tien' : '/tai-xe'}?q=${encodeURIComponent(text)}`)
    setQuery('')
  }

  return (
    <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center gap-3 border-b border-line bg-paper px-4 sm:px-6">
      <button
        type="button"
        onClick={onOpenMenu}
        aria-label="Mở menu"
        className="-ml-1 flex h-9 w-9 items-center justify-center rounded-[6px] text-ink hover:bg-mist lg:hidden"
      >
        <Menu size={20} />
      </button>
      <h1 className="min-w-0 flex-1 truncate text-[20px] font-semibold text-asphalt">{title}</h1>
      <form onSubmit={submit} className="relative hidden w-64 md:block" role="search">
        <Search size={16} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-slate" />
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Tìm tài xế hoặc biển số"
          aria-label="Tìm kiếm nhanh"
          className="h-9 w-full rounded-[6px] border border-line bg-mist pr-3 pl-9 text-[14px] text-ink placeholder:text-slate focus:border-signal focus:bg-paper focus:outline-2 focus:outline-offset-2 focus:outline-signal"
        />
      </form>
      <div className="hidden items-center gap-2.5 sm:flex">
        <div className="text-right">
          <p className="text-[13px] leading-4 font-semibold text-ink">{user?.full_name}</p>
          <p className="text-[12px] leading-4 text-slate">{roleLabel(user?.role)}</p>
        </div>
        <span className="flex h-8 w-8 items-center justify-center rounded-[6px] bg-signal-soft text-[12px] font-semibold text-signal">
          {initials(user?.full_name)}
        </span>
      </div>
    </header>
  )
}

export default function ManagerLayout() {
  const [drawerOpen, setDrawerOpen] = useState(false)
  const location = useLocation()

  useEffect(() => {
    setDrawerOpen(false)
  }, [location.pathname])

  useEffect(() => {
    if (!drawerOpen) return undefined
    const onKey = (event) => {
      if (event.key === 'Escape') setDrawerOpen(false)
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [drawerOpen])

  return (
    <PageTitleProvider>
      <div className="flex min-h-screen bg-mist">
        <aside className="hidden w-60 shrink-0 bg-asphalt lg:block">
          <div className="sticky top-0 h-screen">
            <Sidebar />
          </div>
        </aside>
        {drawerOpen ? (
          <div className="fixed inset-0 z-50 lg:hidden">
            <div className="absolute inset-0 bg-asphalt/45" onClick={() => setDrawerOpen(false)} />
            <aside className="absolute inset-y-0 left-0 w-60 max-w-[85vw] border-r border-ink">
              <Sidebar onNavigate={() => setDrawerOpen(false)} />
              <button
                type="button"
                onClick={() => setDrawerOpen(false)}
                aria-label="Đóng menu"
                className="absolute top-3 right-3 flex h-8 w-8 items-center justify-center rounded-[6px] text-line hover:bg-ink"
              >
                <X size={18} />
              </button>
            </aside>
          </div>
        ) : null}
        <div className="flex min-h-screen min-w-0 flex-1 flex-col">
          <TopBar onOpenMenu={() => setDrawerOpen(true)} />
          <main className="min-w-0 flex-1 p-4 sm:p-6">
            <Outlet />
          </main>
        </div>
      </div>
    </PageTitleProvider>
  )
}
