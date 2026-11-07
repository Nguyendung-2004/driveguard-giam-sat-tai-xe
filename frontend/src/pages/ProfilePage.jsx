import { useState } from 'react'
import { KeyRound } from 'lucide-react'
import { authApi } from '../api/auth'
import { errorMessage } from '../api/client'
import { usePageTitle } from '../context/PageTitleContext'
import { useAuth } from '../context/AuthContext'
import { useMeta } from '../context/MetaContext'
import { useToast } from '../context/ToastContext'
import Card, { DetailList } from '../components/ui/Card'
import Button from '../components/ui/Button'
import Input from '../components/ui/Input'
import { formatDate } from '../utils/format'

const EMPTY = { current: '', next: '', confirm: '' }

export default function ProfilePage() {
  usePageTitle('Hồ sơ cá nhân')
  const { user } = useAuth()
  const { roleLabel } = useMeta()
  const toast = useToast()
  const [form, setForm] = useState(EMPTY)
  const [errors, setErrors] = useState({})
  const [serverError, setServerError] = useState('')
  const [saving, setSaving] = useState(false)

  const set = (key) => (event) => setForm((prev) => ({ ...prev, [key]: event.target.value }))

  const submit = async (event) => {
    event.preventDefault()
    const next = {}
    if (!form.current) next.current = 'Nhập mật khẩu hiện tại.'
    if (form.next.length < 6) next.next = 'Mật khẩu mới tối thiểu 6 ký tự.'
    else if (form.next === form.current) next.next = 'Mật khẩu mới phải khác mật khẩu hiện tại.'
    if (form.confirm !== form.next) next.confirm = 'Mật khẩu nhập lại không khớp.'
    setErrors(next)
    setServerError('')
    if (Object.keys(next).length) return
    setSaving(true)
    try {
      const response = await authApi.changePassword(form.current, form.next)
      toast.success(response?.message || 'Đổi mật khẩu thành công')
      setForm(EMPTY)
    } catch (err) {
      setServerError(errorMessage(err))
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      <Card className="xl:col-span-5" title="Thông tin tài khoản">
        <DetailList
          columns={1}
          items={[
            { label: 'Họ và tên', value: user?.full_name },
            { label: 'Email đăng nhập', value: user?.email },
            { label: 'Số điện thoại', value: user?.phone || '—' },
            { label: 'Vai trò', value: roleLabel(user?.role) },
            { label: 'Ngày tạo tài khoản', value: formatDate(user?.created_at) }
          ]}
        />
        <p className="mt-4 text-[12px] text-slate">Cần thay đổi họ tên, số điện thoại hoặc vai trò? Liên hệ quản trị viên.</p>
      </Card>
      <Card className="xl:col-span-7" title="Đổi mật khẩu">
        <form onSubmit={submit} noValidate className="flex max-w-[420px] flex-col gap-4">
          {serverError ? <p className="rounded-[6px] bg-red-soft px-3 py-2 text-[13px] text-red">{serverError}</p> : null}
          <Input label="Mật khẩu hiện tại" type="password" autoComplete="current-password" value={form.current} onChange={set('current')} error={errors.current} />
          <Input label="Mật khẩu mới" type="password" autoComplete="new-password" value={form.next} onChange={set('next')} error={errors.next} hint="Tối thiểu 6 ký tự" />
          <Input label="Nhập lại mật khẩu mới" type="password" autoComplete="new-password" value={form.confirm} onChange={set('confirm')} error={errors.confirm} />
          <div>
            <Button type="submit" icon={KeyRound} loading={saving}>
              Đổi mật khẩu
            </Button>
          </div>
        </form>
      </Card>
    </div>
  )
}
