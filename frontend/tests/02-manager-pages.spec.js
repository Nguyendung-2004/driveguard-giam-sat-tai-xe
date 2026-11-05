import { test, expect } from '@playwright/test'
import {
  ACCOUNTS,
  apiJson,
  designViolations,
  expectChartBars,
  expectTitle,
  loginAs,
  shot,
  waitReady,
  watchErrors
} from './support/helpers.js'

async function finish(page, errors, name) {
  await waitReady(page)
  await shot(page, name)
  expect(await designViolations(page)).toEqual([])
  expect(errors).toEqual([])
}

test.describe('Trang quản lý với dữ liệu seed', () => {
  let session

  test.beforeEach(async ({ page, request }) => {
    session = await loginAs(page, request, ACCOUNTS.admin)
  })

  test('03 tổng quan', async ({ page, request }) => {
    const errors = watchErrors(page)
    const overview = await apiJson(request, 'GET', '/api/stats/overview', { token: session.token })
    await page.goto('/tong-quan')
    await expectTitle(page, 'Tổng quan')
    for (const label of ['Xe trực tuyến', 'Hành trình đang chạy', 'Sự kiện hôm nay', 'Chờ xử lý']) {
      await expect(page.getByText(label, { exact: true })).toBeVisible()
    }
    await expect(page.getByText('Băng hành trình 24 giờ')).toBeVisible()
    await expect(page.getByTestId('trip-tape')).toHaveCount(overview.vehicle_tapes.length)
    await expect(page.getByText(overview.vehicle_tapes[0].vehicle.plate_number).first()).toBeVisible()
    await expect(page.getByText('Sự kiện 14 ngày gần nhất')).toBeVisible()
    await expect(page.getByText(`Tổng ${new Intl.NumberFormat('vi-VN').format(overview.events_by_day.reduce((s, r) => s + r.count, 0))} sự kiện`, { exact: false })).toBeVisible()
    await expectChartBars(page, 5)
    await expect(page.getByText(overview.top_risk_drivers[0].driver.full_name).first()).toBeVisible()
    await expect(page.getByText('Sự kiện mới nhất')).toBeVisible()
    await finish(page, errors, '03-tong-quan')
  })

  test('04 giám sát trực tiếp', async ({ page, request }) => {
    const errors = watchErrors(page)
    const fleet = await apiJson(request, 'GET', '/api/live/fleet', { token: session.token })
    await page.goto('/giam-sat')
    await expectTitle(page, 'Giám sát trực tiếp')
    await expect(page.getByText('Đang nhận dữ liệu thời gian thực')).toBeVisible()
    await expect(page.getByTestId('live-vehicle-card')).toHaveCount(fleet.length)
    await expect(page.getByTestId('live-vehicle-card').filter({ hasText: fleet[0].vehicle.plate_number })).toBeVisible()
    await expect(page.getByText('Luồng sự kiện')).toBeVisible()
    await expect.poll(async () => page.getByTestId('live-feed').locator('li').count()).toBeGreaterThan(0)
    await page.getByRole('tab', { name: /Ngoại tuyến/ }).click()
    await expect(page.getByRole('tab', { name: /Ngoại tuyến/ })).toHaveAttribute('aria-selected', 'true')
    await page.getByRole('tab', { name: /Tất cả/ }).click()
    await finish(page, errors, '04-giam-sat')
  })

  test('05-06 sự kiện và chi tiết sự kiện', async ({ page, request }) => {
    const errors = watchErrors(page)
    const list = await apiJson(request, 'GET', '/api/events?size=100', { token: session.token })
    await page.goto('/su-kien')
    await expectTitle(page, 'Sự kiện')
    await expect(page.getByText(`${new Intl.NumberFormat('vi-VN').format(list.total)} sự kiện`, { exact: true })).toBeVisible()
    await expect(page.locator('tbody tr')).toHaveCount(20)
    await expect(page.locator('tbody tr').first()).toContainText(list.items[0].driver.full_name)
    await finish(page, errors, '05-su-kien')

    const target = list.items.find((item) => item.snapshot_url && item.trip_id) || list.items.find((item) => item.trip_id) || list.items[0]
    await page.goto(`/su-kien/${target.id}`)
    await expectTitle(page, `Sự kiện #${target.id}`)
    await expect(page.getByRole('heading', { level: 2, name: target.event_label })).toBeVisible()
    await expect(page.getByText('Khung hình minh chứng', { exact: true })).toBeVisible()
    await expect(page.getByText('Thông tin sự kiện')).toBeVisible()
    await expect(page.getByText('Chỉ số tại thời điểm phát hiện')).toBeVisible()
    await expect(page.getByText('Xử lý sự kiện')).toBeVisible()
    await expect(page.getByRole('link', { name: target.driver.full_name })).toBeVisible()
    if (target.trip_id) await expect(page.getByTestId('trip-tape')).toBeVisible()
    if (target.snapshot_url) {
      const image = page.getByRole('img', { name: /Khung hình sự kiện/ })
      await expect(image).toBeVisible()
      await expect.poll(async () => image.evaluate((node) => node.naturalWidth)).toBeGreaterThan(0)
    }
    await finish(page, errors, '06-su-kien-chi-tiet')
  })

  test('07-08 hành trình và chi tiết hành trình', async ({ page, request }) => {
    const errors = watchErrors(page)
    const list = await apiJson(request, 'GET', '/api/trips?size=100', { token: session.token })
    await page.goto('/hanh-trinh')
    await expectTitle(page, 'Hành trình')
    await expect(page.getByText(`${new Intl.NumberFormat('vi-VN').format(list.total)} hành trình`, { exact: true })).toBeVisible()
    await expect(page.locator('tbody tr')).toHaveCount(Math.min(20, list.total))
    await finish(page, errors, '07-hanh-trinh')

    const trip = list.items.find((item) => item.event_count >= 3 && item.status === 'completed') || list.items[0]
    await page.goto(`/hanh-trinh/${trip.id}`)
    await expectTitle(page, `Hành trình #${trip.id}`)
    await expect(page.getByText(trip.vehicle.plate_number).first()).toBeVisible()
    const tape = page.getByTestId('trip-tape')
    await expect(tape).toBeVisible()
    await expect(tape.locator('button')).toHaveCount(trip.event_count)
    await expect(page.locator('tbody tr')).toHaveCount(trip.event_count)
    await tape.locator('button').first().hover()
    await expect(page.getByText(/^M[123] · /).first()).toBeVisible()
    await finish(page, errors, '08-hanh-trinh-chi-tiet')
  })

  test('09-10 tài xế và chi tiết tài xế', async ({ page, request }) => {
    const errors = watchErrors(page)
    const list = await apiJson(request, 'GET', '/api/drivers?size=100', { token: session.token })
    await page.goto('/tai-xe')
    await expectTitle(page, 'Tài xế')
    await expect(page.locator('tbody tr')).toHaveCount(Math.min(20, list.total))
    for (const driver of list.items.slice(0, 3)) {
      await expect(page.getByRole('link', { name: driver.full_name })).toBeVisible()
    }
    const actions = page.getByRole('button', { name: `Xóa ${list.items[0].full_name}` })
    await expect(actions).toBeInViewport()
    await finish(page, errors, '09-tai-xe')

    const driver = list.items.find((item) => item.stats?.events_30d > 0) || list.items[0]
    await page.getByRole('link', { name: driver.full_name }).click()
    await expect(page).toHaveURL(new RegExp(`/tai-xe/${driver.id}$`))
    await expectTitle(page, `Tài xế · ${driver.full_name}`)
    await expect(page.getByText('Băng 7 ngày gộp')).toBeVisible()
    await expect(page.getByText('Sự kiện theo giờ trong ngày')).toBeVisible()
    await expect(page.getByText('Điểm an toàn', { exact: true })).toBeVisible()
    await expect(page.getByTestId('trip-tape')).toBeVisible()
    await expectChartBars(page, 5)
    await expect(page.getByText('Hành trình trong 7 ngày')).toBeVisible()
    await finish(page, errors, '10-tai-xe-chi-tiet')
  })

  test('11 phương tiện', async ({ page, request }) => {
    const errors = watchErrors(page)
    const list = await apiJson(request, 'GET', '/api/vehicles?size=100', { token: session.token })
    await page.goto('/phuong-tien')
    await expectTitle(page, 'Phương tiện')
    await expect(page.locator('tbody tr')).toHaveCount(list.total)
    for (const vehicle of list.items) {
      await expect(page.locator('tbody tr').filter({ hasText: vehicle.plate_number })).toHaveCount(1)
    }
    await expect(page.getByText(list.items[0].device.device_code)).toBeVisible()
    await finish(page, errors, '11-phuong-tien')
  })

  test('12 thiết bị biên', async ({ page, request }) => {
    const errors = watchErrors(page)
    const list = await apiJson(request, 'GET', '/api/devices?size=100', { token: session.token })
    await page.goto('/thiet-bi')
    await expectTitle(page, 'Thiết bị biên')
    await expect(page.locator('tbody tr')).toHaveCount(list.total)
    await expect(page.getByText('DG-EDGE-001', { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Cấp lại khóa' }).first()).toBeVisible()
    await finish(page, errors, '12-thiet-bi')
  })

  test('13 thống kê hành vi', async ({ page, request }) => {
    const errors = watchErrors(page)
    const ranking = await apiJson(request, 'GET', '/api/stats/drivers?days=30', { token: session.token })
    await page.goto('/thong-ke')
    await expectTitle(page, 'Thống kê hành vi')
    await expect(page.getByText('M3 · Nguy hiểm', { exact: true }).first()).toBeVisible()
    await expect(page.getByText('Sự kiện theo thứ trong tuần')).toBeVisible()
    await expect(page.getByText('Tình trạng xử lý')).toBeVisible()
    await expectChartBars(page, 10)
    await expect(page.getByText('Xếp hạng tài xế theo điểm an toàn')).toBeVisible()
    await expect(page.locator('tbody tr')).toHaveCount(ranking.length)
    await expect(page.locator('tbody tr').first()).toContainText(ranking[0].driver.full_name)
    await page.getByLabel('Khoảng thống kê').selectOption('7')
    await expect(page.locator('span').filter({ hasText: /^7 ngày gần nhất$/ }).first()).toBeVisible()
    await page.getByLabel('Khoảng thống kê').selectOption('30')
    await finish(page, errors, '13-thong-ke')
  })

  test('14 người dùng', async ({ page, request }) => {
    const errors = watchErrors(page)
    const list = await apiJson(request, 'GET', '/api/users?size=100', { token: session.token })
    await page.goto('/nguoi-dung')
    await expectTitle(page, 'Người dùng')
    await expect(page.locator('tbody tr')).toHaveCount(Math.min(20, list.total))
    await expect(page.locator('tbody tr').filter({ hasText: 'admin@driveguard.vn' })).toContainText('(Bạn)')
    await expect(page.locator('tbody').getByText('Quản lý đội xe').first()).toBeVisible()
    await finish(page, errors, '14-nguoi-dung')
  })

  test('15 cấu hình ngưỡng', async ({ page, request }) => {
    const errors = watchErrors(page)
    const settings = await apiJson(request, 'GET', '/api/settings', { token: session.token })
    await page.goto('/cai-dat')
    await expectTitle(page, 'Cấu hình ngưỡng cảnh báo')
    await expect(page.getByRole('heading', { name: 'Buồn ngủ (mắt nhắm, PERCLOS)' })).toBeVisible()
    await expect(page.locator('input[id^="setting-"]')).toHaveCount(settings.length)
    const handsOff = settings.find((item) => item.key === 'hands_off_prob_threshold')
    await expect(page.locator('label[for="setting-hands_off_prob_threshold"]')).toHaveText(handsOff.description)
    await expect(page.getByText('Không có thay đổi chưa lưu')).toBeVisible()
    await finish(page, errors, '15-cai-dat')
  })

  test('16 hồ sơ cá nhân và 17 trang 404', async ({ page }) => {
    const errors = watchErrors(page)
    await page.goto('/ho-so')
    await expectTitle(page, 'Hồ sơ cá nhân')
    await expect(page.getByText('admin@driveguard.vn')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Đổi mật khẩu' })).toBeVisible()
    await page.getByRole('button', { name: 'Đổi mật khẩu' }).click()
    await expect(page.getByText('Nhập mật khẩu hiện tại.')).toBeVisible()
    await expect(page.getByText('Mật khẩu mới tối thiểu 6 ký tự.')).toBeVisible()
    await finish(page, errors, '16-ho-so')

    await page.goto('/duong-dan-khong-ton-tai')
    await expect(page.getByRole('heading', { name: 'Không tìm thấy trang' })).toBeVisible()
    await finish(page, errors, '17-trang-404')
  })
})
