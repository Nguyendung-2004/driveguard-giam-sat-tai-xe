import { lazy, Suspense } from 'react'
import { Route, Routes } from 'react-router-dom'
import { FullScreenLoading, HomeRedirect, RequireAuth, RequireRole, RoleLayout } from './routes/guards'
import { LoadingBlock } from './components/ui/Card'

const LoginPage = lazy(() => import('./pages/LoginPage'))
const OverviewPage = lazy(() => import('./pages/OverviewPage'))
const LivePage = lazy(() => import('./pages/LivePage'))
const EventsPage = lazy(() => import('./pages/EventsPage'))
const EventDetailPage = lazy(() => import('./pages/EventDetailPage'))
const TripsPage = lazy(() => import('./pages/TripsPage'))
const TripDetailPage = lazy(() => import('./pages/TripDetailPage'))
const DriversPage = lazy(() => import('./pages/DriversPage'))
const DriverDetailPage = lazy(() => import('./pages/DriverDetailPage'))
const VehiclesPage = lazy(() => import('./pages/VehiclesPage'))
const DevicesPage = lazy(() => import('./pages/DevicesPage'))
const StatsPage = lazy(() => import('./pages/StatsPage'))
const AnalysisPage = lazy(() => import('./pages/AnalysisPage'))
const UsersPage = lazy(() => import('./pages/UsersPage'))
const SettingsPage = lazy(() => import('./pages/SettingsPage'))
const ProfilePage = lazy(() => import('./pages/ProfilePage'))
const MySummaryPage = lazy(() => import('./pages/driver/MySummaryPage'))
const MyTripsPage = lazy(() => import('./pages/driver/MyTripsPage'))
const MyEventsPage = lazy(() => import('./pages/driver/MyEventsPage'))
const NotFoundPage = lazy(() => import('./pages/NotFoundPage'))

const MANAGERS = ['admin', 'manager']
const ADMINS = ['admin']
const DRIVERS = ['driver']

function Page({ roles, children }) {
  const content = <Suspense fallback={<LoadingBlock />}>{children}</Suspense>
  return roles ? <RequireRole roles={roles}>{content}</RequireRole> : content
}

export default function App() {
  return (
    <Suspense fallback={<FullScreenLoading />}>
      <Routes>
        <Route path="/" element={<HomeRedirect />} />
        <Route path="/dang-nhap" element={<LoginPage />} />
        <Route
          element={
            <RequireAuth>
              <RoleLayout />
            </RequireAuth>
          }
        >
          <Route path="/tong-quan" element={<Page roles={MANAGERS}><OverviewPage /></Page>} />
          <Route path="/giam-sat" element={<Page roles={MANAGERS}><LivePage /></Page>} />
          <Route path="/su-kien" element={<Page roles={MANAGERS}><EventsPage /></Page>} />
          <Route path="/su-kien/:id" element={<Page roles={MANAGERS}><EventDetailPage /></Page>} />
          <Route path="/hanh-trinh" element={<Page roles={MANAGERS}><TripsPage /></Page>} />
          <Route path="/hanh-trinh/:id" element={<Page roles={MANAGERS}><TripDetailPage /></Page>} />
          <Route path="/tai-xe" element={<Page roles={MANAGERS}><DriversPage /></Page>} />
          <Route path="/tai-xe/:id" element={<Page roles={MANAGERS}><DriverDetailPage /></Page>} />
          <Route path="/phuong-tien" element={<Page roles={MANAGERS}><VehiclesPage /></Page>} />
          <Route path="/thiet-bi" element={<Page roles={MANAGERS}><DevicesPage /></Page>} />
          <Route path="/thong-ke" element={<Page roles={MANAGERS}><StatsPage /></Page>} />
          <Route path="/phan-tich" element={<Page roles={MANAGERS}><AnalysisPage /></Page>} />
          <Route path="/nguoi-dung" element={<Page roles={ADMINS}><UsersPage /></Page>} />
          <Route path="/cai-dat" element={<Page roles={ADMINS}><SettingsPage /></Page>} />
          <Route path="/ho-so" element={<Page><ProfilePage /></Page>} />
          <Route path="/cua-toi" element={<Page roles={DRIVERS}><MySummaryPage /></Page>} />
          <Route path="/cua-toi/hanh-trinh" element={<Page roles={DRIVERS}><MyTripsPage /></Page>} />
          <Route path="/cua-toi/hanh-trinh/:id" element={<Page roles={DRIVERS}><TripDetailPage driverMode /></Page>} />
          <Route path="/cua-toi/su-kien" element={<Page roles={DRIVERS}><MyEventsPage /></Page>} />
          <Route path="/cua-toi/su-kien/:id" element={<Page roles={DRIVERS}><EventDetailPage driverMode /></Page>} />
        </Route>
        <Route path="*" element={<NotFoundPage />} />
      </Routes>
    </Suspense>
  )
}
