import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Pencil, Plus, Trash2 } from 'lucide-react'
import { driversApi } from '../api/drivers'
import { errorMessage } from '../api/client'
import useAsync from '../hooks/useAsync'
import useQueryFilters from '../hooks/useQueryFilters'
import { usePageTitle } from '../context/PageTitleContext'
import { useToast } from '../context/ToastContext'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Input, { Checkbox } from '../components/ui/Input'
import Select, { toOptions } from '../components/ui/Select'
import Modal from '../components/ui/Modal'
import ConfirmDialog from '../components/ui/ConfirmDialog'
import Table from '../components/ui/Table'
import Pagination from '../components/ui/Pagination'
import PlateNumber from '../components/ui/PlateNumber'
import { Badge, SafetyScore } from '../components/ui/Badges'
import SearchInput, { FilterBar } from '../components/SearchInput'
import { DRIVER_STATUSES, LICENSE_CLASSES } from '../utils/labels'
import { formatHours, formatNumber } from '../utils/format'

const DEFAULTS = { q: '', status: '', page: 1, size: 20 }

const EMPTY_FORM = {
  full_name: '',
  license_number: '',
  license_class: 'E',
  phone: '',
  date_of_birth: '',
  hire_date: '',
  status: 'active',
  create_account: false,
  email: '',
  password: ''
}

export function DriverStatusBadge({ status }) {
  const tone = status === 'active' ? 'safe' : status === 'suspended' ? 'amber' : 'neutral'
  return <Badge tone={tone}>{DRIVER_STATUSES[status] || status}</Badge>
}

function DriverFormModal({ driver, onClose, onSaved }) {
  const isEdit = Boolean(driver?.id)
  const toast = useToast()
  const [form, setForm] = useState(() =>
    isEdit
      ? {
          ...EMPTY_FORM,
          full_name: driver.full_name || '',
          license_number: driver.license_number || '',
          license_class: driver.license_class || 'E',
          phone: driver.phone || '',
          date_of_birth: driver.date_of_birth || '',
          hire_date: driver.hire_date || '',
          status: driver.status || 'active'
        }
      : EMPTY_FORM
  )
  const [errors, setErrors] = useState({})
  const [serverError, setServerError] = useState('')
  const [saving, setSaving] = useState(false)

  const set = (key) => (event) => {
    const value = event.target.type === 'checkbox' ? event.target.checked : event.target.value
    setForm((prev) => ({ ...prev, [key]: value }))
  }

  const validate = () => {
    const next = {}
    if (!form.full_name.trim()) next.full_name = 'Nhập họ tên tài xế.'
    if (!form.license_number.trim()) next.license_number = 'Nhập số giấy phép lái xe.'
    if (!isEdit && form.create_account) {
      if (!/^\S+@\S+\.\S+$/.test(form.email.trim())) next.email = 'Email không hợp lệ.'
      if (form.password.length < 6) next.password = 'Mật khẩu tối thiểu 6 ký tự.'
    }
    setErrors(next)
    return Object.keys(next).length === 0
  }

  const submit = async (event) => {
    event.preventDefault()
    if (!validate()) return
    setSaving(true)
    setServerError('')
    const profile = {
      full_name: form.full_name.trim(),
      license_number: form.license_number.trim(),
      license_class: form.license_class,
      phone: form.phone.trim() || null,
      date_of_birth: form.date_of_birth || null,
      hire_date: form.hire_date || null,
      status: form.status
    }
    try {
      let saved
      if (isEdit) {
        saved = await driversApi.update(driver.id, profile)
        toast.success('Đã cập nhật hồ sơ tài xế', saved.full_name)
      } else {
        const body = { ...profile, create_account: form.create_account }
        if (form.create_account) {
          body.email = form.email.trim()
          body.password = form.password
        }
        saved = await driversApi.create(body)
        toast.success('Đã thêm tài xế', form.create_account ? `Tài khoản đăng nhập: ${body.email}` : saved.full_name)
      }
      onSaved(saved)
    } catch (err) {
      setServerError(errorMessage(err))
      setSaving(false)
    }
  }

  return (
    <Modal
      open
      title={isEdit ? 'Sửa hồ sơ tài xế' : 'Thêm tài xế'}
      description={isEdit ? driver.full_name : 'Hồ sơ dùng để phân công xe và thống kê hành vi.'}
      onClose={onClose}
      size="lg"
      footer={
        <>
          <Button variant="secondary" onClick={onClose} disabled={saving}>
            Hủy
          </Button>
          <Button type="submit" form="driver-form" loading={saving}>
            {isEdit ? 'Lưu thay đổi' : 'Thêm tài xế'}
          </Button>
        </>
      }
    >
      <form id="driver-form" onSubmit={submit} noValidate className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {serverError ? <p className="rounded-[6px] bg-red-soft px-3 py-2 text-[13px] text-red sm:col-span-2">{serverError}</p> : null}
        <Input label="Họ và tên" required value={form.full_name} onChange={set('full_name')} error={errors.full_name} fieldClassName="sm:col-span-2" />
        <Input label="Số giấy phép lái xe" required value={form.license_number} onChange={set('license_number')} error={errors.license_number} />
        <Select label="Hạng GPLX" options={LICENSE_CLASSES.map((c) => ({ value: c, label: c }))} value={form.license_class} onChange={set('license_class')} />
        <Input label="Số điện thoại" type="tel" value={form.phone} onChange={set('phone')} />
        <Select label="Trạng thái" options={toOptions(DRIVER_STATUSES)} value={form.status} onChange={set('status')} />
        <Input label="Ngày sinh" type="date" value={form.date_of_birth} onChange={set('date_of_birth')} />
        <Input label="Ngày vào làm" type="date" value={form.hire_date} onChange={set('hire_date')} />
        {!isEdit ? (
          <div className="flex flex-col gap-4 rounded-[6px] border border-line bg-mist p-3.5 sm:col-span-2">
            <Checkbox
              label="Tạo tài khoản đăng nhập cổng tài xế"
              hint="Tài xế dùng email và mật khẩu này để xem điểm an toàn, hành trình và sự kiện của mình."
              checked={form.create_account}
              onChange={set('create_account')}
            />
            {form.create_account ? (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <Input label="Email đăng nhập" type="email" required value={form.email} onChange={set('email')} error={errors.email} />
                <Input label="Mật khẩu" type="password" required value={form.password} onChange={set('password')} error={errors.password} hint="Tối thiểu 6 ký tự" autoComplete="new-password" />
              </div>
            ) : null}
          </div>
        ) : null}
      </form>
    </Modal>
  )
}

export default function DriversPage() {
  usePageTitle('Tài xế')
  const toast = useToast()
  const [filters, setFilters, resetFilters, activeCount] = useQueryFilters(DEFAULTS)
  const result = useAsync(() => driversApi.list(filters), [JSON.stringify(filters)])
  const [editing, setEditing] = useState(null)
  const [deleting, setDeleting] = useState(null)
  const [deletingBusy, setDeletingBusy] = useState(false)
  const page = result.data

  const confirmDelete = async () => {
    setDeletingBusy(true)
    try {
      await driversApi.remove(deleting.id)
      toast.success('Đã xóa tài xế', deleting.full_name)
      setDeleting(null)
      result.reload(true)
    } catch (err) {
      toast.error('Không xóa được tài xế', errorMessage(err))
      setDeleting(null)
    } finally {
      setDeletingBusy(false)
    }
  }

  const columns = [
    {
      key: 'full_name',
      title: 'Tài xế',
      render: (row) => (
        <div className="min-w-0">
          <Link to={`/tai-xe/${row.id}`} className="font-semibold whitespace-nowrap text-signal hover:underline">
            {row.full_name}
          </Link>
          <p className="text-[12px] whitespace-nowrap text-slate">{row.phone || 'Chưa có số điện thoại'}</p>
        </div>
      )
    },
    {
      key: 'license',
      title: 'GPLX',
      render: (row) => (
        <span className="whitespace-nowrap tabular">
          {row.license_number} <span className="ml-1 rounded-[4px] bg-mist px-1.5 py-0.5 text-[12px] font-semibold text-slate">{row.license_class}</span>
        </span>
      )
    },
    {
      key: 'vehicle',
      title: 'Xe phân công',
      render: (row) => (row.vehicle ? <PlateNumber value={row.vehicle.plate_number} size="sm" /> : <span className="whitespace-nowrap text-slate">Chưa phân công</span>)
    },
    { key: 'status', title: 'Trạng thái', render: (row) => <DriverStatusBadge status={row.status} /> },
    {
      key: 'activity',
      title: '30 ngày',
      align: 'right',
      render: (row) => (
        <div className="whitespace-nowrap tabular">
          <p>{formatNumber(row.stats?.trips_30d, 0)} hành trình</p>
          <p className="text-[12px] text-slate">{formatHours(row.stats?.driving_hours_30d)}</p>
        </div>
      )
    },
    {
      key: 'events',
      title: 'Sự kiện',
      align: 'right',
      render: (row) => (
        <span className="whitespace-nowrap tabular">
          {formatNumber(row.stats?.events_30d, 0)}
          {row.stats?.level3_30d ? <span className="ml-1.5 font-semibold text-red">· {row.stats.level3_30d} M3</span> : null}
        </span>
      )
    },
    { key: 'score', title: 'Điểm an toàn', align: 'right', render: (row) => <SafetyScore value={row.stats?.safety_score} /> },
    {
      key: 'account',
      title: 'Tài khoản',
      render: (row) =>
        row.email ? (
          <span className="block max-w-[180px] truncate text-[12px] text-ink" title={row.email}>
            {row.email}
          </span>
        ) : (
          <span className="text-[12px] whitespace-nowrap text-slate">Chưa có</span>
        )
    },
    {
      key: 'actions',
      title: '',
      align: 'right',
      render: (row) => (
        <div className="flex justify-end gap-1" onClick={(event) => event.stopPropagation()}>
          <Button variant="ghost" size="iconSm" icon={Pencil} aria-label={`Sửa ${row.full_name}`} title="Sửa" onClick={() => setEditing(row)} />
          <Button variant="ghost" size="iconSm" icon={Trash2} aria-label={`Xóa ${row.full_name}`} title="Xóa" className="hover:text-red" onClick={() => setDeleting(row)} />
        </div>
      )
    }
  ]

  return (
    <>
      <Card flush>
        <FilterBar onReset={resetFilters} activeCount={activeCount}>
          <SearchInput className="sm:w-72" placeholder="Tìm theo tên, GPLX, số điện thoại" value={filters.q} onChange={(q) => setFilters({ q })} />
          <Select
            fieldClassName="sm:w-44"
            placeholder="Tất cả trạng thái"
            options={toOptions(DRIVER_STATUSES)}
            value={filters.status}
            onChange={(event) => setFilters({ status: event.target.value })}
          />
          <Button icon={Plus} className="sm:ml-auto" onClick={() => setEditing({})}>
            Thêm tài xế
          </Button>
        </FilterBar>
        <Table
          columns={columns}
          rows={page?.items}
          loading={result.loading}
          error={result.error}
          minWidth={1040}
          emptyTitle={activeCount ? 'Không có tài xế khớp bộ lọc' : 'Chưa có tài xế nào'}
          emptyDescription={activeCount ? 'Thử từ khóa khác.' : 'Thêm hồ sơ tài xế đầu tiên để phân công xe.'}
          emptyAction={!activeCount ? <Button icon={Plus} onClick={() => setEditing({})}>Thêm tài xế</Button> : null}
        />
        {page && page.total > 0 ? <Pagination page={filters.page} size={filters.size} total={page.total} onChange={(next) => setFilters({ page: next })} /> : null}
      </Card>

      {editing ? (
        <DriverFormModal
          driver={editing}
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
        title="Xóa tài xế"
        message={deleting ? `Xóa hồ sơ "${deleting.full_name}"? Tài xế đã có hành trình hoặc sự kiện sẽ không xóa được — hãy chuyển sang trạng thái Nghỉ việc.` : ''}
        confirmLabel="Xóa tài xế"
        loading={deletingBusy}
        onConfirm={confirmDelete}
        onClose={() => setDeleting(null)}
      />
    </>
  )
}

export { DriverFormModal }
