import { useEffect, useState } from 'react'
import { Lock, LockOpen, Pencil, Plus, TriangleAlert } from 'lucide-react'
import { usersApi } from '../api/users'
import { driversApi } from '../api/drivers'
import { errorMessage } from '../api/client'
import useAsync from '../hooks/useAsync'
import useQueryFilters from '../hooks/useQueryFilters'
import { usePageTitle } from '../context/PageTitleContext'
import { useMeta } from '../context/MetaContext'
import { useAuth } from '../context/AuthContext'
import { useToast } from '../context/ToastContext'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Input from '../components/ui/Input'
import Select, { toOptions } from '../components/ui/Select'
import Modal from '../components/ui/Modal'
import ConfirmDialog from '../components/ui/ConfirmDialog'
import Table from '../components/ui/Table'
import Pagination from '../components/ui/Pagination'
import { Badge } from '../components/ui/Badges'
import SearchInput, { FilterBar } from '../components/SearchInput'
import { formatDate } from '../utils/format'

const DEFAULTS = { q: '', role: '', is_active: '', page: 1, size: 20 }

const ROLE_TONES = { admin: 'info', manager: 'safe', driver: 'neutral' }

function UserFormModal({ user, onClose, onSaved }) {
  const isEdit = Boolean(user?.id)
  const { meta, roleLabel } = useMeta()
  const { user: currentUser } = useAuth()
  const toast = useToast()
  const [form, setForm] = useState({
    full_name: user?.full_name || '',
    email: user?.email || '',
    password: '',
    phone: user?.phone || '',
    role: user?.role || 'manager',
    driver_id: ''
  })
  const [freeDrivers, setFreeDrivers] = useState([])
  const [errors, setErrors] = useState({})
  const [serverError, setServerError] = useState('')
  const [saving, setSaving] = useState(false)
  const [confirmUnlink, setConfirmUnlink] = useState(false)

  const isSelf = isEdit && user.id === currentUser?.id
  const alreadyLinked = isEdit && user.role === 'driver' && Boolean(user.driver_id)
  const needsDriverLink = form.role === 'driver' && !alreadyLinked
  const willUnlink = alreadyLinked && form.role !== 'driver'

  useEffect(() => {
    if (!needsDriverLink) return
    driversApi
      .list({ size: 100 })
      .then((page) => setFreeDrivers((page.items || []).filter((driver) => !driver.user_id)))
      .catch(() => setFreeDrivers([]))
  }, [needsDriverLink])

  const set = (key) => (event) => {
    const { value } = event.target
    setForm((prev) => ({ ...prev, [key]: value }))
    setErrors((prev) => (prev[key] ? { ...prev, [key]: undefined } : prev))
  }

  const save = async () => {
    setSaving(true)
    setServerError('')
    try {
      let saved
      if (isEdit) {
        const body = { full_name: form.full_name.trim(), phone: form.phone.trim() || null, role: form.role }
        if (needsDriverLink) body.driver_id = Number(form.driver_id)
        saved = await usersApi.update(user.id, body)
        toast.success('Đã cập nhật người dùng', saved.email)
      } else {
        const body = {
          full_name: form.full_name.trim(),
          email: form.email.trim(),
          password: form.password,
          phone: form.phone.trim() || null,
          role: form.role
        }
        if (form.role === 'driver') body.driver_id = Number(form.driver_id)
        saved = await usersApi.create(body)
        toast.success('Đã tạo tài khoản', saved.email)
      }
      onSaved(saved)
    } catch (err) {
      setServerError(errorMessage(err))
      setSaving(false)
    }
  }

  const submit = (event) => {
    event.preventDefault()
    const next = {}
    if (!form.full_name.trim()) next.full_name = 'Nhập họ tên.'
    if (!isEdit) {
      if (!/^\S+@\S+\.\S+$/.test(form.email.trim())) next.email = 'Email không hợp lệ.'
      if (form.password.length < 6) next.password = 'Mật khẩu tối thiểu 6 ký tự.'
    }
    if (needsDriverLink && !form.driver_id) next.driver_id = 'Chọn hồ sơ tài xế cần liên kết.'
    setErrors(next)
    if (Object.keys(next).length) return
    if (willUnlink) {
      setConfirmUnlink(true)
      return
    }
    save()
  }

  return (
    <>
      <Modal
        open
        title={isEdit ? 'Sửa người dùng' : 'Tạo tài khoản'}
        description={isEdit ? user.email : 'Không có đăng ký công khai — tài khoản do quản trị viên cấp.'}
        onClose={confirmUnlink ? undefined : onClose}
        footer={
          <>
            <Button variant="secondary" onClick={onClose} disabled={saving}>
              Hủy
            </Button>
            <Button type="submit" form="user-form" loading={saving}>
              {isEdit ? 'Lưu thay đổi' : 'Tạo tài khoản'}
            </Button>
          </>
        }
      >
        <form id="user-form" onSubmit={submit} noValidate className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          {serverError ? <p className="rounded-[6px] bg-red-soft px-3 py-2 text-[13px] text-red sm:col-span-2">{serverError}</p> : null}
          <Input label="Họ và tên" required value={form.full_name} onChange={set('full_name')} error={errors.full_name} fieldClassName="sm:col-span-2" />
          <Input label="Email" type="email" required={!isEdit} disabled={isEdit} value={form.email} onChange={set('email')} error={errors.email} />
          <Input label="Số điện thoại" type="tel" value={form.phone} onChange={set('phone')} />
          <Select
            label="Vai trò"
            options={toOptions(meta.roles)}
            value={form.role}
            onChange={set('role')}
            disabled={isSelf}
            hint={isSelf ? 'Không thể tự thay đổi vai trò của chính mình' : undefined}
          />
          {!isEdit ? (
            <Input label="Mật khẩu" type="password" required autoComplete="new-password" value={form.password} onChange={set('password')} error={errors.password} hint="Tối thiểu 6 ký tự" />
          ) : null}
          {needsDriverLink ? (
            <Select
              label="Liên kết hồ sơ tài xế"
              required
              fieldClassName="sm:col-span-2"
              placeholder={freeDrivers.length ? 'Chọn hồ sơ tài xế' : 'Không có hồ sơ tài xế nào chưa có tài khoản'}
              options={freeDrivers.map((driver) => ({ value: String(driver.id), label: `${driver.full_name} · ${driver.license_number}` }))}
              value={form.driver_id}
              onChange={set('driver_id')}
              error={errors.driver_id}
              hint={isEdit ? 'Tài khoản tài xế phải gắn với một hồ sơ tài xế chưa có tài khoản đăng nhập.' : undefined}
            />
          ) : null}
          {willUnlink ? (
            <p className="flex items-start gap-2 rounded-[6px] border border-amber bg-amber-soft px-3 py-2 text-[13px] text-ink sm:col-span-2">
              <TriangleAlert size={16} className="mt-0.5 shrink-0 text-amber" />
              <span>
                Đổi vai trò sang {roleLabel(form.role)} sẽ gỡ liên kết tài khoản khỏi hồ sơ tài xế. Hồ sơ, hành trình và sự kiện vẫn giữ nguyên; có thể liên kết lại bằng cách đổi vai trò về Tài xế.
              </span>
            </p>
          ) : null}
        </form>
      </Modal>
      <ConfirmDialog
        open={confirmUnlink}
        danger
        title="Gỡ liên kết hồ sơ tài xế"
        message={`Đổi vai trò của ${user?.email || ''} sang ${roleLabel(form.role)}? Tài khoản sẽ không còn xem được cổng tài xế và hồ sơ tài xế sẽ không còn tài khoản đăng nhập.`}
        confirmLabel="Đổi vai trò"
        loading={saving}
        onConfirm={() => {
          setConfirmUnlink(false)
          save()
        }}
        onClose={() => setConfirmUnlink(false)}
      />
    </>
  )
}

export default function UsersPage() {
  usePageTitle('Người dùng')
  const { meta, roleLabel } = useMeta()
  const { user: currentUser } = useAuth()
  const toast = useToast()
  const [filters, setFilters, resetFilters, activeCount] = useQueryFilters(DEFAULTS)
  const result = useAsync(() => usersApi.list(filters), [JSON.stringify(filters)])
  const [editing, setEditing] = useState(null)
  const [toggling, setToggling] = useState(null)
  const [busy, setBusy] = useState(false)
  const page = result.data

  const confirmToggle = async () => {
    setBusy(true)
    try {
      const saved = await usersApi.setStatus(toggling.id, !toggling.is_active)
      toast.success(saved.is_active ? 'Đã mở khóa tài khoản' : 'Đã khóa tài khoản', saved.email)
      result.reload(true)
    } catch (err) {
      toast.error('Không đổi được trạng thái', errorMessage(err))
    } finally {
      setBusy(false)
      setToggling(null)
    }
  }

  const columns = [
    {
      key: 'full_name',
      title: 'Người dùng',
      render: (row) => (
        <div>
          <p className="font-semibold whitespace-nowrap text-ink">
            {row.full_name}
            {row.id === currentUser?.id ? <span className="ml-2 text-[12px] font-medium text-signal">(Bạn)</span> : null}
          </p>
          <p className="text-[12px] whitespace-nowrap text-slate">{row.email}</p>
        </div>
      )
    },
    { key: 'phone', title: 'Số điện thoại', render: (row) => <span className="tabular">{row.phone || '—'}</span> },
    { key: 'role', title: 'Vai trò', render: (row) => <Badge tone={ROLE_TONES[row.role]}>{roleLabel(row.role)}</Badge> },
    {
      key: 'is_active',
      title: 'Trạng thái',
      render: (row) =>
        row.is_active ? (
          <Badge tone="safe">Đang hoạt động</Badge>
        ) : (
          <Badge tone="red">
            <Lock size={12} />
            Đã khóa
          </Badge>
        )
    },
    { key: 'created_at', title: 'Ngày tạo', render: (row) => <span className="tabular">{formatDate(row.created_at)}</span> },
    {
      key: 'actions',
      title: '',
      align: 'right',
      render: (row) => (
        <div className="flex justify-end gap-1">
          <Button variant="ghost" size="iconSm" icon={Pencil} aria-label={`Sửa ${row.full_name}`} title="Sửa" onClick={() => setEditing(row)} />
          <Button
            variant="ghost"
            size="sm"
            icon={row.is_active ? Lock : LockOpen}
            disabled={row.id === currentUser?.id}
            title={row.id === currentUser?.id ? 'Không thể tự khóa tài khoản của mình' : undefined}
            className={row.is_active ? 'hover:text-red' : 'hover:text-safe'}
            onClick={() => setToggling(row)}
          >
            {row.is_active ? 'Khóa' : 'Mở khóa'}
          </Button>
        </div>
      )
    }
  ]

  return (
    <>
      <Card flush>
        <FilterBar onReset={resetFilters} activeCount={activeCount}>
          <SearchInput className="sm:w-72" placeholder="Tìm theo tên hoặc email" value={filters.q} onChange={(q) => setFilters({ q })} />
          <Select fieldClassName="sm:w-44" placeholder="Tất cả vai trò" options={toOptions(meta.roles)} value={filters.role} onChange={(e) => setFilters({ role: e.target.value })} />
          <Select
            fieldClassName="sm:w-44"
            placeholder="Mọi trạng thái"
            options={[
              { value: 'true', label: 'Đang hoạt động' },
              { value: 'false', label: 'Đã khóa' }
            ]}
            value={filters.is_active}
            onChange={(e) => setFilters({ is_active: e.target.value })}
          />
          <Button icon={Plus} className="sm:ml-auto" onClick={() => setEditing({})}>
            Tạo tài khoản
          </Button>
        </FilterBar>
        <Table
          columns={columns}
          rows={page?.items}
          loading={result.loading}
          error={result.error}
          minWidth={860}
          rowClassName={(row) => (row.is_active ? '' : 'text-slate')}
          emptyTitle="Không có người dùng khớp bộ lọc"
        />
        {page && page.total > 0 ? <Pagination page={filters.page} size={filters.size} total={page.total} onChange={(next) => setFilters({ page: next })} /> : null}
      </Card>

      {editing ? (
        <UserFormModal
          user={editing}
          onClose={() => setEditing(null)}
          onSaved={() => {
            setEditing(null)
            result.reload(true)
          }}
        />
      ) : null}

      <ConfirmDialog
        open={Boolean(toggling)}
        danger={toggling?.is_active}
        title={toggling?.is_active ? 'Khóa tài khoản' : 'Mở khóa tài khoản'}
        message={
          toggling
            ? toggling.is_active
              ? `Khóa tài khoản ${toggling.email}? Người dùng sẽ bị đăng xuất và không đăng nhập được cho đến khi mở khóa.`
              : `Mở khóa tài khoản ${toggling.email}? Người dùng đăng nhập lại được ngay.`
            : ''
        }
        confirmLabel={toggling?.is_active ? 'Khóa tài khoản' : 'Mở khóa'}
        loading={busy}
        onConfirm={confirmToggle}
        onClose={() => setToggling(null)}
      />
    </>
  )
}
