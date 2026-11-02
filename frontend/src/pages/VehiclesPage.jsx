import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Pencil, Plus, Trash2 } from 'lucide-react'
import { vehiclesApi } from '../api/vehicles'
import { driversApi } from '../api/drivers'
import { errorMessage } from '../api/client'
import useAsync from '../hooks/useAsync'
import useQueryFilters from '../hooks/useQueryFilters'
import { usePageTitle } from '../context/PageTitleContext'
import { useToast } from '../context/ToastContext'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Input from '../components/ui/Input'
import Select, { toOptions } from '../components/ui/Select'
import Modal from '../components/ui/Modal'
import ConfirmDialog from '../components/ui/ConfirmDialog'
import Table from '../components/ui/Table'
import Pagination from '../components/ui/Pagination'
import PlateNumber from '../components/ui/PlateNumber'
import { Badge, DeviceStatus } from '../components/ui/Badges'
import SearchInput, { FilterBar } from '../components/SearchInput'
import { VEHICLE_STATUSES, VEHICLE_TYPES } from '../utils/labels'

const DEFAULTS = { q: '', status: '', vehicle_type: '', page: 1, size: 20 }

function VehicleStatusBadge({ status }) {
  const tone = status === 'active' ? 'safe' : status === 'maintenance' ? 'amber' : 'neutral'
  return <Badge tone={tone}>{VEHICLE_STATUSES[status] || status}</Badge>
}

function VehicleFormModal({ vehicle, onClose, onSaved }) {
  const isEdit = Boolean(vehicle?.id)
  const toast = useToast()
  const [drivers, setDrivers] = useState([])
  const [form, setForm] = useState({
    plate_number: vehicle?.plate_number || '',
    name: vehicle?.name || '',
    vehicle_type: vehicle?.vehicle_type || 'bus',
    capacity: vehicle?.capacity || '',
    status: vehicle?.status || 'active',
    current_driver_id: vehicle?.current_driver?.id ? String(vehicle.current_driver.id) : ''
  })
  const [errors, setErrors] = useState({})
  const [serverError, setServerError] = useState('')
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    driversApi
      .options()
      .then((list) => {
        const current = vehicle?.current_driver
        if (current && !list.some((item) => item.id === current.id)) list = [current, ...list]
        setDrivers(list)
      })
      .catch(() => setDrivers(vehicle?.current_driver ? [vehicle.current_driver] : []))
  }, [vehicle])

  const set = (key) => (event) => setForm((prev) => ({ ...prev, [key]: event.target.value }))

  const submit = async (event) => {
    event.preventDefault()
    const next = {}
    if (!form.plate_number.trim()) next.plate_number = 'Nhập biển số xe, ví dụ 51B-123.45.'
    if (!form.name.trim()) next.name = 'Nhập tên hoặc dòng xe.'
    setErrors(next)
    if (Object.keys(next).length) return
    setSaving(true)
    setServerError('')
    const body = {
      plate_number: form.plate_number.trim().toUpperCase(),
      name: form.name.trim(),
      vehicle_type: form.vehicle_type,
      capacity: form.capacity.trim() || null,
      status: form.status,
      current_driver_id: form.current_driver_id ? Number(form.current_driver_id) : null
    }
    try {
      const saved = isEdit ? await vehiclesApi.update(vehicle.id, body) : await vehiclesApi.create(body)
      toast.success(isEdit ? 'Đã cập nhật phương tiện' : 'Đã thêm phương tiện', saved.plate_number)
      onSaved(saved)
    } catch (err) {
      setServerError(errorMessage(err))
      setSaving(false)
    }
  }

  return (
    <Modal
      open
      title={isEdit ? 'Sửa phương tiện' : 'Thêm phương tiện'}
      description={isEdit ? vehicle.plate_number : 'Mỗi xe gắn tối đa một thiết bị biên và một tài xế phân công.'}
      onClose={onClose}
      footer={
        <>
          <Button variant="secondary" onClick={onClose} disabled={saving}>
            Hủy
          </Button>
          <Button type="submit" form="vehicle-form" loading={saving}>
            {isEdit ? 'Lưu thay đổi' : 'Thêm phương tiện'}
          </Button>
        </>
      }
    >
      <form id="vehicle-form" onSubmit={submit} noValidate className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {serverError ? <p className="rounded-[6px] bg-red-soft px-3 py-2 text-[13px] text-red sm:col-span-2">{serverError}</p> : null}
        <Input label="Biển số" required placeholder="51B-123.45" value={form.plate_number} onChange={set('plate_number')} error={errors.plate_number} />
        <Select label="Loại xe" options={toOptions(VEHICLE_TYPES)} value={form.vehicle_type} onChange={set('vehicle_type')} />
        <Input label="Tên xe" required placeholder="Thaco Mobihome 34 giường" value={form.name} onChange={set('name')} error={errors.name} fieldClassName="sm:col-span-2" />
        <Input label="Sức chứa / tải trọng" placeholder="34 giường, 15 tấn…" value={form.capacity} onChange={set('capacity')} />
        <Select label="Trạng thái" options={toOptions(VEHICLE_STATUSES)} value={form.status} onChange={set('status')} />
        <Select
          label="Tài xế phân công"
          fieldClassName="sm:col-span-2"
          placeholder="Chưa phân công"
          options={drivers.map((driver) => ({ value: String(driver.id), label: driver.full_name }))}
          value={form.current_driver_id}
          onChange={set('current_driver_id')}
          hint="Chỉ hiển thị tài xế đang làm việc. Tài xế đã phân công cho xe khác sẽ bị từ chối."
        />
      </form>
    </Modal>
  )
}

export default function VehiclesPage() {
  usePageTitle('Phương tiện')
  const toast = useToast()
  const [filters, setFilters, resetFilters, activeCount] = useQueryFilters(DEFAULTS)
  const result = useAsync(() => vehiclesApi.list(filters), [JSON.stringify(filters)])
  const [editing, setEditing] = useState(null)
  const [deleting, setDeleting] = useState(null)
  const [busy, setBusy] = useState(false)
  const page = result.data

  const confirmDelete = async () => {
    setBusy(true)
    try {
      await vehiclesApi.remove(deleting.id)
      toast.success('Đã xóa phương tiện', deleting.plate_number)
      result.reload(true)
    } catch (err) {
      toast.error('Không xóa được phương tiện', errorMessage(err))
    } finally {
      setBusy(false)
      setDeleting(null)
    }
  }

  const columns = [
    { key: 'plate_number', title: 'Biển số', render: (row) => <PlateNumber value={row.plate_number} /> },
    {
      key: 'name',
      title: 'Tên xe',
      render: (row) => (
        <div>
          <p className="font-medium whitespace-nowrap text-ink">{row.name}</p>
          <p className="text-[12px] text-slate">{[VEHICLE_TYPES[row.vehicle_type], row.capacity].filter(Boolean).join(' · ')}</p>
        </div>
      )
    },
    {
      key: 'driver',
      title: 'Tài xế phân công',
      render: (row) =>
        row.current_driver ? (
          <Link to={`/tai-xe/${row.current_driver.id}`} className="whitespace-nowrap text-signal hover:underline">
            {row.current_driver.full_name}
          </Link>
        ) : (
          <span className="text-slate">Chưa phân công</span>
        )
    },
    {
      key: 'device',
      title: 'Thiết bị biên',
      render: (row) =>
        row.device ? (
          <div className="flex flex-col">
            <span className="text-[12px] font-semibold text-ink tabular">{row.device.device_code}</span>
            <DeviceStatus status={row.device.status} className="text-[12px]" />
          </div>
        ) : (
          <span className="text-slate">Chưa gắn thiết bị</span>
        )
    },
    { key: 'status', title: 'Trạng thái', render: (row) => <VehicleStatusBadge status={row.status} /> },
    {
      key: 'actions',
      title: '',
      align: 'right',
      render: (row) => (
        <div className="flex justify-end gap-1">
          <Button variant="ghost" size="iconSm" icon={Pencil} aria-label={`Sửa ${row.plate_number}`} title="Sửa" onClick={() => setEditing(row)} />
          <Button variant="ghost" size="iconSm" icon={Trash2} aria-label={`Xóa ${row.plate_number}`} title="Xóa" className="hover:text-red" onClick={() => setDeleting(row)} />
        </div>
      )
    }
  ]

  return (
    <>
      <Card flush>
        <FilterBar onReset={resetFilters} activeCount={activeCount}>
          <SearchInput className="sm:w-64" placeholder="Tìm theo biển số, tên xe" value={filters.q} onChange={(q) => setFilters({ q })} />
          <Select fieldClassName="sm:w-40" placeholder="Tất cả loại xe" options={toOptions(VEHICLE_TYPES)} value={filters.vehicle_type} onChange={(event) => setFilters({ vehicle_type: event.target.value })} />
          <Select fieldClassName="sm:w-44" placeholder="Tất cả trạng thái" options={toOptions(VEHICLE_STATUSES)} value={filters.status} onChange={(event) => setFilters({ status: event.target.value })} />
          <Button icon={Plus} className="sm:ml-auto" onClick={() => setEditing({})}>
            Thêm phương tiện
          </Button>
        </FilterBar>
        <Table
          columns={columns}
          rows={page?.items}
          loading={result.loading}
          error={result.error}
          minWidth={900}
          emptyTitle={activeCount ? 'Không có phương tiện khớp bộ lọc' : 'Chưa có phương tiện nào'}
          emptyDescription={activeCount ? 'Thử từ khóa khác.' : 'Thêm xe đầu tiên rồi gắn thiết bị biên để bắt đầu giám sát.'}
        />
        {page && page.total > 0 ? <Pagination page={filters.page} size={filters.size} total={page.total} onChange={(next) => setFilters({ page: next })} /> : null}
      </Card>

      {editing ? (
        <VehicleFormModal
          vehicle={editing}
          onClose={() => setEditing(null)}
          onSaved={() => {
            setEditing(null)
            result.reload(true)
          }}
        />
      ) : null}

      <ConfirmDialog
        open={Boolean(deleting)}
        danger
        title="Xóa phương tiện"
        message={deleting ? `Xóa xe ${deleting.plate_number}? Xe đã có hành trình hoặc sự kiện sẽ không xóa được — hãy chuyển sang trạng thái Ngừng hoạt động.` : ''}
        confirmLabel="Xóa phương tiện"
        loading={busy}
        onConfirm={confirmDelete}
        onClose={() => setDeleting(null)}
      />
    </>
  )
}
