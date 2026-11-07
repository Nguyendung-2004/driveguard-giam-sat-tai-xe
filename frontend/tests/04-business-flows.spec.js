import { test, expect } from '@playwright/test'
import {
  ACCOUNTS,
  TEST_DEVICE_KEY,
  apiJson,
  expectTitle,
  loginAs,
  readFixture,
  shot,
  stamp,
  vietnamIso,
  waitReady,
  watchErrors
} from './support/helpers.js'

function toast(page, text) {
  return page.locator('[aria-live="polite"] > div').filter({ hasText: text })
}

test.describe('Luồng nghiệp vụ quản lý', () => {
  let session

  test.beforeEach(async ({ page, request }) => {
    session = await loginAs(page, request, ACCOUNTS.admin)
  })

  test('tạo, sửa rồi xóa tài xế', async ({ page }) => {
    const errors = watchErrors(page)
    const code = stamp()
    const name = `Kiểm Thử Tài Xế ${code}`
    const license = `E2E${code}`

    await page.goto('/tai-xe')
    await expectTitle(page, 'Tài xế')
    await waitReady(page)
    await page.getByRole('button', { name: 'Thêm tài xế' }).first().click()
    const dialog = page.getByRole('dialog', { name: 'Thêm tài xế' })
    await expect(dialog).toBeVisible()
    await dialog.getByLabel('Họ và tên').fill(name)
    await dialog.getByLabel('Số giấy phép lái xe').fill(license)
    await dialog.getByLabel('Hạng GPLX').selectOption('D')
    await dialog.getByLabel('Số điện thoại').fill('0909000111')
    await dialog.getByLabel('Ngày vào làm').fill('2026-09-01')
    await shot(page, '30-tai-xe-them-moi')
    await dialog.getByRole('button', { name: 'Thêm tài xế' }).click()
    await expect(dialog).toBeHidden()
    await expect(toast(page, 'Đã thêm tài xế')).toBeVisible()

    await page.getByPlaceholder('Tìm theo tên, GPLX, số điện thoại').fill(license)
    await expect(page).toHaveURL(new RegExp(`q=${license}`))
    const row = page.locator('tbody tr').filter({ hasText: name })
    await expect(row).toHaveCount(1)
    await expect(page.locator('tbody tr')).toHaveCount(1)
    await expect(row).toContainText('Đang làm việc')

    await row.getByRole('button', { name: `Sửa ${name}` }).click()
    const edit = page.getByRole('dialog', { name: 'Sửa hồ sơ tài xế' })
    await expect(edit.getByLabel('Họ và tên')).toHaveValue(name)
    await edit.getByLabel('Số điện thoại').fill('0909000222')
    await edit.getByLabel('Trạng thái').selectOption('suspended')
    await edit.getByRole('button', { name: 'Lưu thay đổi' }).click()
    await expect(edit).toBeHidden()
    await expect(toast(page, 'Đã cập nhật hồ sơ tài xế')).toBeVisible()
    await expect(row).toContainText('0909000222')
    await expect(row).toContainText('Tạm đình chỉ')
    await waitReady(page)
    await shot(page, '31-tai-xe-sua')

    await row.getByRole('button', { name: `Xóa ${name}` }).click()
    const confirm = page.getByRole('dialog', { name: 'Xóa tài xế' })
    await expect(confirm).toContainText(name)
    await shot(page, '32-tai-xe-xoa-xac-nhan')
    await confirm.getByRole('button', { name: 'Xóa tài xế' }).click()
    await expect(toast(page, 'Đã xóa tài xế')).toBeVisible()
    await expect(page.getByText('Không có tài xế khớp bộ lọc')).toBeVisible()
    expect(errors).toEqual([])
  })

  test('tạo phương tiện mới rồi xóa', async ({ page }) => {
    const errors = watchErrors(page)
    const code = stamp()
    const plate = `99E-${code.slice(0, 3)}.${code.slice(3, 5)}`

    await page.goto('/phuong-tien')
    await expectTitle(page, 'Phương tiện')
    await waitReady(page)
    await page.getByRole('button', { name: 'Thêm phương tiện' }).click()
    const dialog = page.getByRole('dialog', { name: 'Thêm phương tiện' })
    await dialog.getByLabel('Biển số').fill(plate)
    await dialog.getByLabel('Loại xe').selectOption('truck')
    await dialog.getByLabel('Tên xe').fill('Hino 500 kiểm thử tự động')
    await dialog.getByLabel('Sức chứa / tải trọng').fill('15 tấn')
    await dialog.getByLabel('Trạng thái').selectOption('maintenance')
    await shot(page, '33-phuong-tien-them-moi')
    await dialog.getByRole('button', { name: 'Thêm phương tiện' }).click()
    await expect(dialog).toBeHidden()
    await expect(toast(page, 'Đã thêm phương tiện')).toBeVisible()

    await page.getByPlaceholder('Tìm theo biển số, tên xe').fill(plate)
    const row = page.locator('tbody tr').filter({ hasText: plate })
    await expect(row).toHaveCount(1)
    await expect(row).toContainText('Xe tải · 15 tấn')
    await expect(row).toContainText('Đang bảo dưỡng')
    await expect(row).toContainText('Chưa gắn thiết bị')

    await row.getByRole('button', { name: `Xóa ${plate}` }).click()
    await page.getByRole('dialog', { name: 'Xóa phương tiện' }).getByRole('button', { name: 'Xóa phương tiện' }).click()
    await expect(toast(page, 'Đã xóa phương tiện')).toBeVisible()
    await expect(page.getByText('Không có phương tiện khớp bộ lọc')).toBeVisible()
    expect(errors).toEqual([])
  })

  test('tạo thiết bị biên, hiển thị khóa, cấp lại khóa rồi xóa', async ({ page, request }) => {
    const errors = watchErrors(page)
    const code = `DG-E2E-${stamp()}`

    await page.goto('/thiet-bi')
    await expectTitle(page, 'Thiết bị biên')
    await waitReady(page)
    await page.getByRole('button', { name: 'Thêm thiết bị' }).click()
    const dialog = page.getByRole('dialog', { name: 'Thêm thiết bị biên' })
    await dialog.getByLabel('Mã thiết bị').fill(code)
    await dialog.getByLabel('Tên thiết bị').fill('Camera cabin kiểm thử tự động')
    await dialog.getByRole('button', { name: 'Tạo thiết bị' }).click()

    const keyDialog = page.getByRole('dialog', { name: 'Khóa thiết bị biên' })
    await expect(keyDialog).toBeVisible()
    await expect(keyDialog).toContainText(code)
    await expect(keyDialog).toContainText('Khóa chỉ hiển thị một lần')
    const firstKey = await keyDialog.getByTestId('device-api-key').inputValue()
    expect(firstKey).toMatch(/^dgk_/)
    await shot(page, '34-thiet-bi-khoa-moi')
    await keyDialog.getByRole('button', { name: 'Tôi đã lưu khóa' }).click()
    await expect(keyDialog).toBeHidden()

    const config = await apiJson(request, 'GET', '/api/device/config', { deviceKey: firstKey })
    expect(config.device.device_code).toBe(code)

    await page.getByPlaceholder('Tìm theo mã hoặc tên thiết bị').fill(code)
    const row = page.locator('tbody tr').filter({ hasText: code })
    await expect(row).toHaveCount(1)
    await row.getByRole('button', { name: 'Cấp lại khóa' }).click()
    const confirm = page.getByRole('dialog', { name: 'Cấp lại khóa thiết bị' })
    await expect(confirm).toContainText(code)
    await confirm.getByRole('button', { name: 'Cấp lại khóa' }).click()
    await expect(keyDialog).toBeVisible()
    const secondKey = await keyDialog.getByTestId('device-api-key').inputValue()
    expect(secondKey).toMatch(/^dgk_/)
    expect(secondKey).not.toBe(firstKey)
    await shot(page, '35-thiet-bi-cap-lai-khoa')
    await keyDialog.getByRole('button', { name: 'Tôi đã lưu khóa' }).click()

    const oldKey = await request.get('/api/device/config', { headers: { 'X-Device-Key': firstKey } })
    expect(oldKey.status()).toBe(401)
    expect((await oldKey.json()).detail).toBe('Khóa thiết bị không hợp lệ')
    await apiJson(request, 'GET', '/api/device/config', { deviceKey: secondKey })

    await row.getByRole('button', { name: `Xóa ${code}` }).click()
    await page.getByRole('dialog', { name: 'Xóa thiết bị' }).getByRole('button', { name: 'Xóa thiết bị' }).click()
    await expect(toast(page, 'Đã xóa thiết bị')).toBeVisible()
    await expect(page.getByText('Không có thiết bị khớp từ khóa')).toBeVisible()
    expect(errors).toEqual([])
  })

  test('xử lý sự kiện: đổi trạng thái và ghi chú', async ({ page, request }) => {
    const errors = watchErrors(page)
    const event = await apiJson(request, 'POST', '/api/device/events', {
      deviceKey: TEST_DEVICE_KEY,
      expectStatus: 201,
      multipart: {
        payload: JSON.stringify({
          client_event_id: `e2e-review-${Date.now()}`,
          event_type: 'phone_usage',
          level: 2,
          confidence: 0.87,
          duration_seconds: 4.2,
          started_at: vietnamIso(-60000),
          metrics: { phone_prob: 0.87, yaw: 18.5, pitch: -12.1 }
        }),
        snapshot: { name: 'snapshot.jpg', mimeType: 'image/jpeg', buffer: readFixture('snapshot.jpg') }
      }
    })
    expect(event.status).toBe('new')
    const note = `Đã gọi nhắc tài xế cất điện thoại, kiểm thử ${stamp()}`

    await page.goto(`/su-kien/${event.id}`)
    await expectTitle(page, `Sự kiện #${event.id}`)
    await expect(page.getByRole('heading', { level: 2, name: 'Sử dụng điện thoại' })).toBeVisible()
    await expect(page.getByText('Mới', { exact: true }).first()).toBeVisible()
    const image = page.getByRole('img', { name: /Khung hình sự kiện/ })
    await expect(image).toBeVisible()
    await expect.poll(async () => image.evaluate((node) => node.naturalWidth)).toBeGreaterThan(0)
    await expect(page.getByText('Xác suất dùng điện thoại')).toBeVisible()

    await page.getByLabel('Đã xử lý', { exact: true }).check()
    await page.getByLabel('Ghi chú').fill(note)
    await page.getByRole('button', { name: 'Lưu xử lý' }).click()
    await expect(toast(page, 'Đã cập nhật xử lý sự kiện')).toBeVisible()
    await expect(page.locator('p').filter({ hasText: note })).toBeVisible()
    await expect(page.getByText(new RegExp(`^${session.user.full_name} · `))).toBeVisible()
    await expect(page.getByRole('button', { name: 'Đánh dấu đã xử lý' })).toHaveCount(0)
    await waitReady(page)
    await shot(page, '36-su-kien-xu-ly')

    const saved = await apiJson(request, 'GET', `/api/events/${event.id}`, { token: session.token })
    expect(saved.status).toBe('resolved')
    expect(saved.note).toBe(note)
    expect(saved.reviewed_by.id).toBe(session.user.id)
    expect(errors).toEqual([])
  })

  test('lọc sự kiện theo mức 3', async ({ page, request }) => {
    const errors = watchErrors(page)
    const level3 = await apiJson(request, 'GET', '/api/events?level=3&size=1', { token: session.token })
    const all = await apiJson(request, 'GET', '/api/events?size=1', { token: session.token })
    expect(level3.total).toBeGreaterThan(0)
    expect(level3.total).toBeLessThan(all.total)
    const format = (value) => new Intl.NumberFormat('vi-VN').format(value)

    await page.goto('/su-kien')
    await expectTitle(page, 'Sự kiện')
    await expect(page.getByText(`${format(all.total)} sự kiện`, { exact: true })).toBeVisible()
    await page.getByLabel('Mức', { exact: true }).selectOption({ label: 'M3 · Nguy hiểm' })
    await expect(page).toHaveURL(/level=3/)
    await expect(page.getByText(`${format(level3.total)} sự kiện`, { exact: true })).toBeVisible()
    await waitReady(page)
    await expect.poll(async () => {
      const texts = await page.locator('tbody tr').allInnerTexts()
      return texts.length === Math.min(20, level3.total) && texts.every((text) => text.includes('M3 · Nguy hiểm'))
    }).toBe(true)
    await expect(page.getByRole('button', { name: 'Xóa bộ lọc (1)' })).toBeVisible()
    await shot(page, '37-su-kien-loc-muc-3')

    await page.reload()
    await expect(page.getByLabel('Mức', { exact: true })).toHaveValue('3')
    await page.getByRole('button', { name: 'Xóa bộ lọc (1)' }).click()
    await expect(page).not.toHaveURL(/level=3/)
    await expect(page.getByText(`${format(all.total)} sự kiện`, { exact: true })).toBeVisible()
    expect(errors).toEqual([])
  })

  test('đổi ngưỡng cấu hình, lưu, rồi khôi phục mặc định', async ({ page, request }) => {
    const errors = watchErrors(page)
    const original = await apiJson(request, 'GET', '/api/settings', { token: session.token })
    const target = original.find((item) => item.key === 'ear_closed_threshold') || original[0]
    const changed = Math.round((Number(target.default_value) + 0.03) * 1000) / 1000
    try {
      await page.goto('/cai-dat')
      await expectTitle(page, 'Cấu hình ngưỡng cảnh báo')
      const input = page.locator(`#setting-${target.key}`)
      await input.fill(String(changed))
      await expect(page.getByText('tham số đã thay đổi, chưa lưu')).toBeVisible()
      await expect(input).toHaveClass(/border-signal/)
      await shot(page, '38-cai-dat-thay-doi')
      await page.getByRole('button', { name: 'Lưu thay đổi' }).click()
      await expect(toast(page, 'Đã lưu cấu hình ngưỡng')).toBeVisible()
      await expect(page.getByText('Không có thay đổi chưa lưu')).toBeVisible()

      const afterSave = await apiJson(request, 'GET', '/api/settings', { token: session.token })
      expect(Number(afterSave.find((item) => item.key === target.key).value)).toBeCloseTo(changed, 5)
      const deviceConfig = await apiJson(request, 'GET', '/api/device/config', { deviceKey: TEST_DEVICE_KEY })
      expect(Number(deviceConfig.settings[target.key])).toBeCloseTo(changed, 5)

      await page.reload()
      await expect(page.locator(`#setting-${target.key}`)).toHaveValue(String(changed))
      await expect(page.getByRole('button', { name: 'Dùng mặc định' }).first()).toBeVisible()

      await page.getByRole('button', { name: 'Khôi phục mặc định' }).click()
      const confirm = page.getByRole('dialog', { name: 'Khôi phục ngưỡng mặc định' })
      await confirm.getByRole('button', { name: 'Khôi phục mặc định' }).click()
      await expect(toast(page, 'Đã khôi phục ngưỡng mặc định')).toBeVisible()
      await expect(page.locator(`#setting-${target.key}`)).toHaveValue(String(target.default_value))
      await waitReady(page)
      await shot(page, '39-cai-dat-khoi-phuc')
      const afterReset = await apiJson(request, 'GET', '/api/settings', { token: session.token })
      for (const item of afterReset) expect(Number(item.value)).toBeCloseTo(Number(item.default_value), 6)
    } finally {
      const values = Object.fromEntries(original.map((item) => [item.key, Number(item.value)]))
      await apiJson(request, 'PUT', '/api/settings', { token: session.token, data: { values } })
    }
    expect(errors).toEqual([])
  })

  test('tạo người dùng mới, khóa rồi mở khóa', async ({ page, request }) => {
    const errors = watchErrors(page)
    const code = stamp()
    const email = `e2e.${code}@driveguard.vn`
    const password = 'KiemThu@123'
    const name = `Kiểm Thử Quản Lý ${code}`

    await page.goto('/nguoi-dung')
    await expectTitle(page, 'Người dùng')
    await waitReady(page)
    await page.getByRole('button', { name: 'Tạo tài khoản' }).click()
    const dialog = page.getByRole('dialog', { name: 'Tạo tài khoản' })
    await dialog.getByLabel('Họ và tên').fill(name)
    await dialog.getByLabel('Email').fill(email)
    await dialog.getByLabel('Số điện thoại').fill('0908000333')
    await dialog.getByLabel('Vai trò').selectOption('manager')
    await dialog.getByLabel('Mật khẩu').fill(password)
    await shot(page, '40-nguoi-dung-tao-moi')
    await dialog.getByRole('button', { name: 'Tạo tài khoản' }).click()
    await expect(dialog).toBeHidden()
    await expect(toast(page, 'Đã tạo tài khoản')).toBeVisible()

    await page.getByPlaceholder('Tìm theo tên hoặc email').fill(email)
    const row = page.locator('tbody tr').filter({ hasText: email })
    await expect(row).toHaveCount(1)
    await expect(row).toContainText('Đang hoạt động')
    await expect(row).toContainText('Quản lý đội xe')
    await apiJson(request, 'POST', '/api/auth/login', { data: { email, password } })

    await row.getByRole('button', { name: 'Khóa', exact: true }).click()
    const lock = page.getByRole('dialog', { name: 'Khóa tài khoản' })
    await expect(lock).toContainText(email)
    await lock.getByRole('button', { name: 'Khóa tài khoản' }).click()
    await expect(toast(page, 'Đã khóa tài khoản')).toBeVisible()
    await expect(row).toContainText('Đã khóa')
    await waitReady(page)
    await shot(page, '41-nguoi-dung-da-khoa')
    const locked = await request.post('/api/auth/login', { data: { email, password } })
    expect(locked.status()).toBe(403)
    expect((await locked.json()).detail).toBe('Tài khoản đã bị khóa')

    await row.getByRole('button', { name: 'Mở khóa', exact: true }).click()
    await page.getByRole('dialog', { name: 'Mở khóa tài khoản' }).getByRole('button', { name: 'Mở khóa', exact: true }).click()
    await expect(toast(page, 'Đã mở khóa tài khoản')).toBeVisible()
    await expect(row).toContainText('Đang hoạt động')
    await apiJson(request, 'POST', '/api/auth/login', { data: { email, password } })
    expect(errors).toEqual([])
  })

  test('đổi vai trò người dùng sang tài xế có liên kết hồ sơ rồi đổi lại', async ({ page, request }) => {
    const errors = watchErrors(page)
    const code = stamp()
    const email = `e2e.role.${code}@driveguard.vn`
    const driverName = `Kiểm Thử Hồ Sơ ${code}`
    const profile = await apiJson(request, 'POST', '/api/drivers', {
      token: session.token,
      data: { full_name: driverName, license_number: `E2E${code}`, license_class: 'C', status: 'active' }
    })
    const created = await apiJson(request, 'POST', '/api/users', {
      token: session.token,
      data: { full_name: `Kiểm Thử Đổi Vai Trò ${code}`, email, password: 'KiemThu@123', role: 'manager' }
    })

    await page.goto('/nguoi-dung')
    await expectTitle(page, 'Người dùng')
    await waitReady(page)
    await page.getByPlaceholder('Tìm theo tên hoặc email').fill(email)
    const row = page.locator('tbody tr').filter({ hasText: email })
    await expect(row).toHaveCount(1)

    await row.getByRole('button', { name: /^Sửa / }).click()
    const dialog = page.getByRole('dialog', { name: 'Sửa người dùng' })
    await dialog.getByLabel('Vai trò').selectOption('driver')
    const link = dialog.getByLabel('Liên kết hồ sơ tài xế')
    await expect(link).toBeVisible()
    await dialog.getByRole('button', { name: 'Lưu thay đổi' }).click()
    await expect(dialog).toContainText('Chọn hồ sơ tài xế cần liên kết.')
    await expect(link.locator('option', { hasText: driverName })).toHaveCount(1)
    await link.selectOption(String(profile.id))
    await shot(page, '42-nguoi-dung-doi-sang-tai-xe')
    await dialog.getByRole('button', { name: 'Lưu thay đổi' }).click()
    await expect(dialog).toBeHidden()
    await expect(toast(page, 'Đã cập nhật người dùng')).toBeVisible()
    await expect(row).toContainText('Tài xế')
    let users = await apiJson(request, 'GET', `/api/users?q=${encodeURIComponent(email)}`, { token: session.token })
    expect(users.items[0].role).toBe('driver')
    expect(users.items[0].driver_id).toBe(profile.id)

    await row.getByRole('button', { name: /^Sửa / }).click()
    const again = page.getByRole('dialog', { name: 'Sửa người dùng' })
    await expect(again.getByLabel('Liên kết hồ sơ tài xế')).toHaveCount(0)
    await again.getByLabel('Vai trò').selectOption('manager')
    await expect(again).toContainText('sẽ gỡ liên kết tài khoản khỏi hồ sơ tài xế')
    await again.getByRole('button', { name: 'Lưu thay đổi' }).click()
    const confirm = page.getByRole('dialog', { name: 'Gỡ liên kết hồ sơ tài xế' })
    await expect(confirm).toContainText(email)
    await shot(page, '43-nguoi-dung-xac-nhan-go-lien-ket')
    await confirm.getByRole('button', { name: 'Đổi vai trò' }).click()
    await expect(toast(page, 'Đã cập nhật người dùng')).toBeVisible()
    await expect(row).toContainText('Quản lý đội xe')
    users = await apiJson(request, 'GET', `/api/users?q=${encodeURIComponent(email)}`, { token: session.token })
    expect(users.items[0].role).toBe('manager')
    expect(users.items[0].driver_id).toBeNull()
    expect(created.id).toBe(users.items[0].id)
    const detail = await apiJson(request, 'GET', `/api/drivers/${profile.id}`, { token: session.token })
    expect(detail.email).toBeNull()
    expect(errors).toEqual([])
  })
})
