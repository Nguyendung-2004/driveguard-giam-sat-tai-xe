import { useEffect, useMemo, useState } from 'react'
import { Info, RotateCcw, Save } from 'lucide-react'
import { settingsApi } from '../api/settings'
import { errorMessage } from '../api/client'
import useAsync from '../hooks/useAsync'
import { usePageTitle } from '../context/PageTitleContext'
import { useToast } from '../context/ToastContext'
import Card, { ErrorBlock, LoadingBlock } from '../components/ui/Card'
import Button from '../components/ui/Button'
import Input from '../components/ui/Input'
import ConfirmDialog from '../components/ui/ConfirmDialog'
import { SETTING_GROUPS } from '../utils/labels'
import { formatDateTime, formatNumber, parseDateTime } from '../utils/format'

function groupOf(key) {
  const group = SETTING_GROUPS.find((item) => item.prefixes.some((prefix) => key.startsWith(prefix)))
  return group ? group.key : 'other'
}

function toText(value) {
  return value === null || value === undefined ? '' : String(value)
}

export default function SettingsPage() {
  usePageTitle('Cấu hình ngưỡng cảnh báo')
  const toast = useToast()
  const result = useAsync(() => settingsApi.list(), [])
  const [values, setValues] = useState({})
  const [saving, setSaving] = useState(false)
  const [confirmReset, setConfirmReset] = useState(false)
  const [resetting, setResetting] = useState(false)
  const [errors, setErrors] = useState({})

  const settings = result.data || []

  useEffect(() => {
    if (!result.data) return
    const next = {}
    result.data.forEach((item) => {
      next[item.key] = toText(item.value)
    })
    setValues(next)
    setErrors({})
  }, [result.data])

  const groups = useMemo(() => {
    const map = new Map(SETTING_GROUPS.map((group) => [group.key, { ...group, items: [] }]))
    map.set('other', { key: 'other', title: 'Khác', items: [] })
    settings.forEach((item) => map.get(groupOf(item.key)).items.push(item))
    return [...map.values()].filter((group) => group.items.length)
  }, [settings])

  const changedKeys = settings.filter((item) => Number(values[item.key]) !== Number(item.value) || values[item.key] === '').map((item) => item.key)
  const lastUpdated = settings.reduce((latest, item) => {
    const d = parseDateTime(item.updated_at)
    return d && (!latest || d > latest) ? d : latest
  }, null)

  const save = async () => {
    const nextErrors = {}
    const payload = {}
    settings.forEach((item) => {
      const raw = String(values[item.key] ?? '').replace(',', '.').trim()
      const number = Number(raw)
      if (raw === '' || Number.isNaN(number)) nextErrors[item.key] = 'Nhập một số hợp lệ.'
      else if (number < 0) nextErrors[item.key] = 'Giá trị không được âm.'
      else payload[item.key] = number
    })
    setErrors(nextErrors)
    if (Object.keys(nextErrors).length) {
      toast.error('Chưa lưu được cấu hình', `Có ${Object.keys(nextErrors).length} giá trị không hợp lệ, kiểm tra các ô được đánh dấu đỏ.`)
      return
    }
    setSaving(true)
    try {
      const saved = await settingsApi.save(payload)
      result.setData(saved)
      toast.success('Đã lưu cấu hình ngưỡng', 'Thiết bị biên tự đồng bộ trong vòng 60 giây.')
    } catch (err) {
      toast.error('Không lưu được cấu hình', errorMessage(err))
    } finally {
      setSaving(false)
    }
  }

  const reset = async () => {
    setResetting(true)
    try {
      const saved = await settingsApi.reset()
      result.setData(saved)
      toast.success('Đã khôi phục ngưỡng mặc định')
    } catch (err) {
      toast.error('Không khôi phục được', errorMessage(err))
    } finally {
      setResetting(false)
      setConfirmReset(false)
    }
  }

  if (result.loading && !result.data) return <LoadingBlock />
  if (result.error && !result.data) return <ErrorBlock message={result.error} onRetry={result.reload} />

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 rounded-[8px] border border-line bg-paper p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex gap-2.5 text-[13px] text-ink">
          <Info size={16} className="mt-0.5 shrink-0 text-signal" />
          <span>
            Ngưỡng áp dụng cho bộ phân tích cửa sổ trượt tại thiết bị biên. Edge client đồng bộ cấu hình mỗi 60 giây.
            {lastUpdated ? <span className="text-slate"> Cập nhật gần nhất: {formatDateTime(lastUpdated)}.</span> : null}
          </span>
        </div>
        <Button variant="secondary" icon={RotateCcw} onClick={() => setConfirmReset(true)}>
          Khôi phục mặc định
        </Button>
      </div>

      {groups.map((group) => (
        <Card key={group.key} title={group.title} subtitle={`${group.items.length} tham số`}>
          <div className="grid grid-cols-1 gap-x-6 gap-y-5 md:grid-cols-2">
            {group.items.map((item) => {
              const changed = changedKeys.includes(item.key)
              const differsFromDefault = item.default_value !== undefined && Number(values[item.key]) !== Number(item.default_value)
              return (
                <div key={item.key} className="flex flex-col gap-1.5">
                  <label htmlFor={`setting-${item.key}`} className="text-[13px] font-medium text-ink">
                    {item.description}
                  </label>
                  <div className="flex items-center gap-2">
                    <input
                      id={`setting-${item.key}`}
                      type="number"
                      step="any"
                      min="0"
                      inputMode="decimal"
                      value={values[item.key] ?? ''}
                      onChange={(event) => setValues((prev) => ({ ...prev, [item.key]: event.target.value }))}
                      className={`h-9 w-36 rounded-[6px] border bg-paper px-3 text-[14px] text-ink tabular focus:outline-2 focus:outline-offset-2 focus:outline-signal ${errors[item.key] ? 'border-red' : changed ? 'border-signal bg-signal-soft' : 'border-line hover:border-slate'}`}
                    />
                    {differsFromDefault ? (
                      <button
                        type="button"
                        className="h-8 rounded-[6px] px-2 text-[12px] font-medium text-signal hover:bg-signal-soft"
                        onClick={() => setValues((prev) => ({ ...prev, [item.key]: toText(item.default_value) }))}
                      >
                        Dùng mặc định
                      </button>
                    ) : null}
                  </div>
                  <p className={`text-[12px] ${errors[item.key] ? 'text-red' : 'text-slate'}`}>
                    {errors[item.key] || (
                      <>
                        <span className="tabular">{item.key}</span> · Mặc định {formatNumber(item.default_value, 3)}
                      </>
                    )}
                  </p>
                </div>
              )
            })}
          </div>
        </Card>
      ))}

      <div className="sticky bottom-0 z-20 -mx-4 -mb-4 border-t border-line bg-paper sm:-mx-6 sm:-mb-6">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <span className="text-[13px] text-slate">
            {changedKeys.length ? (
              <>
                <span className="font-semibold text-signal tabular">{changedKeys.length}</span> tham số đã thay đổi, chưa lưu
              </>
            ) : (
              'Không có thay đổi chưa lưu'
            )}
          </span>
          <div className="flex gap-2">
            <Button
              variant="secondary"
              disabled={!changedKeys.length || saving}
              onClick={() => {
                const next = {}
                settings.forEach((item) => {
                  next[item.key] = toText(item.value)
                })
                setValues(next)
                setErrors({})
              }}
            >
              Hoàn tác
            </Button>
            <Button icon={Save} loading={saving} disabled={!changedKeys.length} onClick={save}>
              Lưu thay đổi
            </Button>
          </div>
        </div>
      </div>

      <ConfirmDialog
        open={confirmReset}
        title="Khôi phục ngưỡng mặc định"
        message="Toàn bộ tham số sẽ trở về giá trị mặc định của hệ thống. Thiết bị biên áp dụng lại trong vòng 60 giây."
        confirmLabel="Khôi phục mặc định"
        loading={resetting}
        onConfirm={reset}
        onClose={() => setConfirmReset(false)}
      />
    </div>
  )
}
