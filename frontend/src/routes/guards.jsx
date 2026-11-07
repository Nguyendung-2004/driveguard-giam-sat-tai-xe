import { Navigate, useLocation } from 'react-router-dom'
import { homePathFor, useAuth } from '../context/AuthContext'
import ManagerLayout from '../layouts/ManagerLayout'
import DriverLayout from '../layouts/DriverLayout'

export function FullScreenLoading() {
  return (
    <div className="flex min-h-screen items-center justify-center gap-2 bg-mist text-[13px] text-slate">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-line border-t-signal" />
      Đang tải
    </div>
  )
}

export function RequireAuth({ children }) {
  const { user, ready } = useAuth()
  const location = useLocation()
  if (!ready) return <FullScreenLoading />
  if (!user) return <Navigate to="/dang-nhap" replace state={{ from: location.pathname + location.search }} />
  return children
}

export function RequireRole({ roles, children }) {
  const { user } = useAuth()
  if (!user) return <Navigate to="/dang-nhap" replace />
  if (!roles.includes(user.role)) return <Navigate to={homePathFor(user)} replace />
  return children
}

export function RoleLayout() {
  const { user } = useAuth()
  if (user?.role === 'driver') return <DriverLayout />
  return <ManagerLayout />
}

export function HomeRedirect() {
  const { user, ready } = useAuth()
  if (!ready) return <FullScreenLoading />
  return <Navigate to={homePathFor(user)} replace />
}
