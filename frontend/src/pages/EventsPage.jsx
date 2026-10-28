import { useEffect, useState } from 'react'
import { eventsApi } from '../api/events'
import { driversApi } from '../api/drivers'
import { vehiclesApi } from '../api/vehicles'
import useAsync from '../hooks/useAsync'
import useQueryFilters from '../hooks/useQueryFilters'
import { usePageTitle } from '../context/PageTitleContext'
import { useMeta } from '../context/MetaContext'
import Card from '../components/ui/Card'
import Select, { toOptions } from '../components/ui/Select'
import Input from '../components/ui/Input'
import Pagination from '../components/ui/Pagination'
import EventsTable from '../components/EventsTable'
import { FilterBar } from '../components/SearchInput'
import { formatNumber } from '../utils/format'

const DEFAULTS = {
  event_type: '',
  level: '',
  status: '',
  driver_id: '',
  vehicle_id: '',
  date_from: '',
  date_to: '',
  page: 1,
  size: 20
}

export default function EventsPage() {
  usePageTitle('Sự kiện')
  const { meta } = useMeta()
  const [filters, setFilters, resetFilters, activeCount] = useQueryFilters(DEFAULTS)
  const [drivers, setDrivers] = useState([])
  const [vehicles, setVehicles] = useState([])

  useEffect(() => {
    driversApi.options().then(setDrivers).catch(() => setDrivers([]))
    vehiclesApi.options().then(setVehicles).catch(() => setVehicles([]))
  }, [])

  const result = useAsync(() => eventsApi.list(filters), [JSON.stringify(filters)])
  const page = result.data

  const levelOptions = Object.entries(meta.levels || {}).map(([value, label]) => ({ value, label: `M${value} · ${label}` }))

  return (
    <Card flush>
      <FilterBar onReset={resetFilters} activeCount={activeCount}>
        <Select
          label="Loại sự kiện"
          fieldClassName="sm:w-52"
          placeholder="Tất cả loại"
          options={toOptions(meta.event_types)}
          value={filters.event_type}
          onChange={(event) => setFilters({ event_type: event.target.value })}
        />
        <Select
          label="Mức"
          fieldClassName="sm:w-40"
          placeholder="Tất cả mức"
          options={levelOptions}
          value={filters.level}
          onChange={(event) => setFilters({ level: event.target.value })}
        />
        <Select
          label="Trạng thái"
          fieldClassName="sm:w-44"
          placeholder="Tất cả trạng thái"
          options={toOptions(meta.event_statuses)}
          value={filters.status}
          onChange={(event) => setFilters({ status: event.target.value })}
        />
        <Select
          label="Tài xế"
          fieldClassName="sm:w-48"
          placeholder="Tất cả tài xế"
          options={drivers.map((driver) => ({ value: String(driver.id), label: driver.full_name }))}
          value={filters.driver_id}
          onChange={(event) => setFilters({ driver_id: event.target.value })}
        />
        <Select
          label="Phương tiện"
          fieldClassName="sm:w-40"
          placeholder="Tất cả xe"
          options={vehicles.map((vehicle) => ({ value: String(vehicle.id), label: vehicle.plate_number }))}
          value={filters.vehicle_id}
          onChange={(event) => setFilters({ vehicle_id: event.target.value })}
        />
        <Input
          label="Từ ngày"
          type="date"
          fieldClassName="sm:w-40"
          value={filters.date_from}
          max={filters.date_to || undefined}
          onChange={(event) => setFilters({ date_from: event.target.value })}
        />
        <Input
          label="Đến ngày"
          type="date"
          fieldClassName="sm:w-40"
          value={filters.date_to}
          min={filters.date_from || undefined}
          onChange={(event) => setFilters({ date_to: event.target.value })}
        />
      </FilterBar>
      <div className="flex items-center justify-between gap-3 px-4 py-2.5 text-[13px] text-slate">
        <span className="tabular">{page ? `${formatNumber(page.total, 0)} sự kiện` : ' '}</span>
        <label className="flex items-center gap-2">
          Mỗi trang
          <Select
            className="h-8 w-20"
            options={[20, 50, 100].map((n) => ({ value: String(n), label: String(n) }))}
            value={String(filters.size)}
            onChange={(event) => setFilters({ size: Number(event.target.value) })}
          />
        </label>
      </div>
      <div className="border-t border-line">
        <EventsTable
          rows={page?.items}
          loading={result.loading}
          error={result.error}
          emptyTitle={activeCount ? 'Không có sự kiện khớp bộ lọc' : 'Chưa có sự kiện nào'}
          emptyDescription={activeCount ? 'Thử nới rộng khoảng ngày hoặc bỏ bớt điều kiện lọc.' : 'Chưa có sự kiện nào trong khoảng thời gian này.'}
        />
      </div>
      {page && page.total > 0 ? (
        <Pagination page={filters.page} size={filters.size} total={page.total} onChange={(next) => setFilters({ page: next })} />
      ) : null}
    </Card>
  )
}
