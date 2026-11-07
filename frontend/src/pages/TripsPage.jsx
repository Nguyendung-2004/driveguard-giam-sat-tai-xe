import { useEffect, useState } from 'react'
import { tripsApi } from '../api/trips'
import { driversApi } from '../api/drivers'
import { vehiclesApi } from '../api/vehicles'
import useAsync from '../hooks/useAsync'
import useQueryFilters from '../hooks/useQueryFilters'
import { usePageTitle } from '../context/PageTitleContext'
import Card from '../components/ui/Card'
import Select, { toOptions } from '../components/ui/Select'
import Input from '../components/ui/Input'
import Pagination from '../components/ui/Pagination'
import TripsTable from '../components/TripsTable'
import { FilterBar } from '../components/SearchInput'
import { TRIP_STATUSES } from '../utils/labels'
import { formatNumber } from '../utils/format'

const DEFAULTS = { driver_id: '', vehicle_id: '', status: '', date_from: '', date_to: '', page: 1, size: 20 }

export default function TripsPage() {
  usePageTitle('Hành trình')
  const [filters, setFilters, resetFilters, activeCount] = useQueryFilters(DEFAULTS)
  const [drivers, setDrivers] = useState([])
  const [vehicles, setVehicles] = useState([])

  useEffect(() => {
    driversApi.options().then(setDrivers).catch(() => setDrivers([]))
    vehiclesApi.options().then(setVehicles).catch(() => setVehicles([]))
  }, [])

  const result = useAsync(() => tripsApi.list(filters), [JSON.stringify(filters)])
  const page = result.data

  return (
    <Card flush>
      <FilterBar onReset={resetFilters} activeCount={activeCount}>
        <Select
          label="Tài xế"
          fieldClassName="sm:w-52"
          placeholder="Tất cả tài xế"
          options={drivers.map((driver) => ({ value: String(driver.id), label: driver.full_name }))}
          value={filters.driver_id}
          onChange={(event) => setFilters({ driver_id: event.target.value })}
        />
        <Select
          label="Phương tiện"
          fieldClassName="sm:w-44"
          placeholder="Tất cả xe"
          options={vehicles.map((vehicle) => ({ value: String(vehicle.id), label: vehicle.plate_number }))}
          value={filters.vehicle_id}
          onChange={(event) => setFilters({ vehicle_id: event.target.value })}
        />
        <Select
          label="Trạng thái"
          fieldClassName="sm:w-40"
          placeholder="Tất cả"
          options={toOptions(TRIP_STATUSES)}
          value={filters.status}
          onChange={(event) => setFilters({ status: event.target.value })}
        />
        <Input
          label="Từ ngày"
          type="date"
          fieldClassName="sm:w-40"
          value={filters.date_from}
          onChange={(event) => setFilters({ date_from: event.target.value })}
        />
        <Input
          label="Đến ngày"
          type="date"
          fieldClassName="sm:w-40"
          value={filters.date_to}
          onChange={(event) => setFilters({ date_to: event.target.value })}
        />
      </FilterBar>
      <div className="px-4 py-2.5 text-[13px] text-slate tabular">{page ? `${formatNumber(page.total, 0)} hành trình` : ' '}</div>
      <div className="border-t border-line">
        <TripsTable rows={page?.items} loading={result.loading} error={result.error} />
      </div>
      {page && page.total > 0 ? (
        <Pagination page={filters.page} size={filters.size} total={page.total} onChange={(next) => setFilters({ page: next })} />
      ) : null}
    </Card>
  )
}
