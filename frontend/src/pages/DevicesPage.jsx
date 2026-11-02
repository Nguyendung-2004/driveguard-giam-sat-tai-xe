import { useEffect, useRef, useState } from 'react'
import { Check, Copy, KeyRound, Pencil, Plus, Trash2, TriangleAlert } from 'lucide-react'
import { devicesApi } from '../api/devices'
import { vehiclesApi } from '../api/vehicles'
import { errorMessage } from '../api/client'
import useAsync from '../hooks/useAsync'
import useQueryFilters from '../hooks/useQueryFilters'
import { usePageTitle } from '../context/PageTitleContext'
import { useToast } from '../context/ToastContext'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Input, { Checkbox } from '../components/ui/Input'
import Select from '../components/ui/Select'
import Modal from '../components/ui/Modal'
import ConfirmDialog from '../components/ui/ConfirmDialog'
import Table from '../components/ui/Table'
import Pagination from '../components/ui/Pagination'
import PlateNumber from '../components/ui/PlateNumber'
import { Badge, DeviceStatus } from '../components/ui/Badges'
import SearchInput, { FilterBar } from '../components/SearchInput'
import { formatDateTime, formatRelative } from '../utils/format'

const DEFAULTS = { q: '', page: 1, size: 20 }

function DeviceFormModal({ device, onClose, onSaved }) {
  const isEdit = Boolean(device?.id)
  const toast = useToast()
  const [vehicles, setVehicles] = useState([])
  const [form, setForm] = useState({
    device_code: device?.device_code || '',
    name: device?.name || '',
    vehicle_id: device?.vehicle?.id ? String(device.vehicle.id) : '',
    is_enabled: device?.is_enabled ?? true
  })
  const [errors, setErrors] = useState({})
  const [serverError, setServerError] = useState('')
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    vehiclesApi
      .options()
      .then((list) => {
        const current = device?.vehicle
        if (current && !list.some((item) => item.id === current.id)) list = [current, ...list]
        setVehicles(list)
      })
      .catch(() => setVehicles(device?.vehicle ? [device.vehicle] : []))
  }, [device])

  const submit = async (event) => {
    event.preventDefault()
    const next = {}
    if (!isEdit && !form.device_code.trim()) next.device_code = 'Nhập mã thiết bị, ví dụ DG-EDGE-007.'
    if (!form.name.trim()) next.name = 'Nhập tên thiết bị.'
    setErrors(next)
    if (Object.keys(next).length) return
    setSaving(true)
    setServerError('')
    const common = {
      name: form.name.trim(),
      vehicle_id: form.vehicle_id ? Number(form.vehicle_id) : null,
      is_enabled: Boolean(form.is_enabled)
    }
    try {
      if (isEdit) {
        const saved = await devicesApi.update(device.id, common)
        toast.success('Đã cập nhật thiết bị', saved.device_code)
        onSaved(saved, null)
      } else {
        const saved = await devicesApi.create({ device_code: form.device_code.trim().toUpperCase(), ...common })
        onSaved(saved, saved.api_key)
      }
    } catch (err) {
      setServerError(errorMessage(err))
      setSaving(false)
    }
  }

  return (
    <Modal
      open
      title={isEdit ? 'Sửa thiết bị biên' : 'Thêm thiết bị biên'}
      description={isEdit ? device.device_code : 'Sau khi tạo, hệ thống cấp khóa thiết bị và chỉ hiển thị đúng một lần.'}
      onClose={onClose}
      footer={
        <>
          <Button variant="secondary" onClick={onClose} disabled={saving}>
            Hủy
          </Button>
          <Button type="submit" form="device-form" loading={saving}>
            {isEdit ? 'Lưu thay đổi' : 'Tạo thiết bị'}
          </Button>
        </>
      }
    >
      <form id="device-form" onSubmit={submit} noValidate className="flex flex-col gap-4">
        {serverError ? <p className="rounded-[6px] bg-red-soft px-3 py-2 text-[13px] text-red">{serverError}</p> : null}
        <Input
          label="Mã thiết bị"
          required={!isEdit}
          disabled={isEdit}
          placeholder="DG-EDGE-007"
          value={form.device_code}
          onChange={(e) => setForm((p) => ({ ...p, device_code: e.target.value }))}
          error={errors.device_code}
          hint={isEdit ? 'Mã thiết bị không thay đổi được sau khi tạo.' : undefined}
        />
        <Input
          label="Tên thiết bị"
          required
          placeholder="Camera cabin xe 51B-123.45"
          value={form.name}
          onChange={(e) => setForm((p) => ({ ...p, name: e.target.value }))}
          error={errors.name}
        />
        <Select
          label="Gắn với phương tiện"
          placeholder="Chưa gắn"
          options={vehicles.map((vehicle) => ({ value: String(vehicle.id), label: vehicle.plate_number }))}
          value={form.vehicle_id}
          onChange={(e) => setForm((p) => ({ ...p, vehicle_id: e.target.value }))}
          hint="Mỗi xe chỉ gắn tối đa một thiết bị."
        />
        <Checkbox
          label="Cho phép thiết bị kết nối"
          hint="Tắt để chặn thiết bị gửi dữ liệu mà không cần xóa."
          checked={form.is_enabled}
          onChange={(e) => setForm((p) => ({ ...p, is_enabled: e.target.checked }))}
        />
      </form>
    </Modal>
  )
}

function ApiKeyModal({ device, apiKey, onClose }) {
  const [copied, setCopied] = useState(false)
  const inputRef = useRef(null)

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(apiKey)
      setCopied(true)
    } catch {
      inputRef.current?.select()
      try {
        document.execCommand('copy')
        setCopied(true)
      } catch {
        setCopied(false)
      }
    }
  }

  return (
    <Modal
      open
      size="md"
      closeOnBackdrop={false}
      title="Khóa thiết bị biên"
      description={`${device.device_code} · ${device.name}`}
      onClose={onClose}
      footer={
        <Button onClick={onClose} data-autofocus>
          Tôi đã lưu khóa
        </Button>
      }
    >
      <div className="flex gap-2.5 rounded-[6px] border-l-4 border-amber bg-amber-soft px-3 py-2.5 text-[13px] text-ink">
        <TriangleAlert size={16} className="mt-0.5 shrink-0 text-amber" />
        <span>Khóa chỉ hiển thị một lần. Sao chép và cấu hình vào edge client (header X-Device-Key) trước khi đóng cửa sổ này.</span>
      </div>
      <div className="mt-4 flex gap-2">
        <input
          ref={inputRef}
          readOnly
          value={apiKey}
          aria-label="Khóa thiết bị"
          onFocus={(e) => e.target.select()}
          className="h-9 min-w-0 flex-1 rounded-[6px] border border-line bg-mist px-3 text-[14px] font-semibold text-asphalt tabular"
          data-testid="device-api-key"
        />
        <Button variant={copied ? 'secondary' : 'primary'} icon={copied ? Check : Copy} onClick={copy}>
          {copied ? 'Đã sao chép' : 'Sao chép'}
        </Button>
      </div>
    </Modal>
  )
}

export default function DevicesPage() {
  usePageTitle('Thiết bị biên')
  const toast = useToast()
  const [filters, setFilters, resetFilters, activeCount] = useQueryFilters(DEFAULTS)
  const result = useAsync(() => devicesApi.list(filters), [JSON.stringify(filters)])
  const [editing, setEditing] = useState(null)
  const [deleting, setDeleting] = useState(null)
  const [regenerating, setRegenerating] = useState(null)
  const [busy, setBusy] = useState(false)
  const [keyInfo, setKeyInfo] = useState(null)
  const [now, setNow] = useState(() => new Date())
  const page = result.data

  useEffect(() => {
    const timer = setInterval(() => {
      setNow(new Date())
      result.reload(true)
    }, 15000)
    return () => clearInterval(timer)
  }, [result.reload])

  const confirmDelete = async () => {
    setBusy(true)
    try {
      await devicesApi.remove(deleting.id)
      toast.success('Đã xóa thiết bị', deleting.device_code)
      result.reload(true)
    } catch (err) {
      toast.error('Không xóa được thiết bị', errorMessage(err))
    } finally {
      setBusy(false)
      setDeleting(null)
    }
  }

  const confirmRegenerate = async () => {
    setBusy(true)
    try {
      const saved = await devicesApi.regenerateKey(regenerating.id)
      setKeyInfo({ device: saved, apiKey: saved.api_key })
      result.reload(true)
    } catch (err) {
      toast.error('Không cấp lại được khóa', errorMessage(err))
    } finally {
      setBusy(false)
      setRegenerating(null)
    }
  }

  const columns = [
    {
      key: 'device_code',
      title: 'Thiết bị',
      render: (row) => (
        <div>
          <p className="font-semibold whitespace-nowrap text-ink tabular">{row.device_code}</p>
          <p className="text-[12px] whitespace-nowrap text-slate">{row.name}</p>
        </div>
      )
    },
    { key: 'vehicle', title: 'Phương tiện', render: (row) => (row.vehicle ? <PlateNumber value={row.vehicle.plate_number} size="sm" /> : <span className="text-slate">Chưa gắn</span>) },
    { key: 'status', title: 'Kết nối', render: (row) => <DeviceStatus status={row.status} /> },
    {
      key: 'last_seen_at',
      title: 'Lần cuối liên lạc',
      render: (row) => (
        <span className="whitespace-nowrap tabular" title={row.last_seen_at ? formatDateTime(row.last_seen_at, true) : undefined}>
          {row.last_seen_at ? formatRelative(row.last_seen_at, now) : 'Chưa kết nối'}
        </span>
      )
    },
    { key: 'model_version', title: 'Phiên bản mô hình', render: (row) => <span className="tabular">{row.model_version || '—'}</span> },
    { key: 'is_enabled', title: 'Cho phép', render: (row) => (row.is_enabled ? <Badge tone="safe">Đang bật</Badge> : <Badge tone="neutral">Đã tắt</Badge>) },
    {
      key: 'actions',
      title: '',
      align: 'right',
      render: (row) => (
        <div className="flex justify-end gap-1">
          <Button variant="ghost" size="sm" icon={KeyRound} onClick={() => setRegenerating(row)}>
            Cấp lại khóa
          </Button>
          <Button variant="ghost" size="iconSm" icon={Pencil} aria-label={`Sửa ${row.device_code}`} title="Sửa" onClick={() => setEditing(row)} />
          <Button variant="ghost" size="iconSm" icon={Trash2} aria-label={`Xóa ${row.device_code}`} title="Xóa" className="hover:text-red" onClick={() => setDeleting(row)} />
        </div>
      )
    }
  ]

  return (
    <>
      <Card flush>
        <FilterBar onReset={resetFilters} activeCount={activeCount}>
          <SearchInput className="sm:w-72" placeholder="Tìm theo mã hoặc tên thiết bị" value={filters.q} onChange={(q) => setFilters({ q })} />
          <Button icon={Plus} className="sm:ml-auto" onClick={() => setEditing({})}>
            Thêm thiết bị
          </Button>
        </FilterBar>
        <Table
          columns={columns}
          rows={page?.items}
          loading={result.loading && !page}
          error={result.error}
          minWidth={1000}
          emptyTitle={activeCount ? 'Không có thiết bị khớp từ khóa' : 'Chưa có thiết bị biên nào'}
          emptyDescription={activeCount ? 'Thử từ khóa khác.' : 'Thêm thiết bị và gắn vào xe để nhận dữ liệu giám sát.'}
        />
        {page && page.total > 0 ? <Pagination page={filters.page} size={filters.size} total={page.total} onChange={(next) => setFilters({ page: next })} /> : null}
      </Card>

      {editing ? (
        <DeviceFormModal
          device={editing}
          onClose={() => setEditing(null)}
          onSaved={(saved, apiKey) => {
            setEditing(null)
            result.reload(true)
            if (apiKey) setKeyInfo({ device: saved, apiKey })
          }}
        />
      ) : null}

      {keyInfo ? <ApiKeyModal device={keyInfo.device} apiKey={keyInfo.apiKey} onClose={() => setKeyInfo(null)} /> : null}

      <ConfirmDialog
        open={Boolean(regenerating)}
        title="Cấp lại khóa thiết bị"
        message={regenerating ? `Khóa hiện tại của ${regenerating.device_code} sẽ ngừng hoạt động ngay. Edge client cần cập nhật khóa mới để tiếp tục gửi dữ liệu.` : ''}
        confirmLabel="Cấp lại khóa"
        loading={busy}
        onConfirm={confirmRegenerate}
        onClose={() => setRegenerating(null)}
      />

      <ConfirmDialog
        open={Boolean(deleting)}
        danger
        title="Xóa thiết bị"
        message={deleting ? `Xóa thiết bị ${deleting.device_code}? Thiết bị đã ghi nhận hành trình hoặc sự kiện sẽ không xóa được — hãy tắt quyền kết nối thay thế.` : ''}
        confirmLabel="Xóa thiết bị"
        loading={busy}
        onConfirm={confirmDelete}
        onClose={() => setDeleting(null)}
      />
    </>
  )
}
