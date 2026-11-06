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

test.describe('Cổng tài xế', () => {
  test('18-22 tổng quan, hành trình, sự kiện của tôi', async ({ page, request }) => {
    const errors = watchErrors(page)
    const session = await loginAs(page, request, ACCOUNTS.driver)
    const summary = await apiJson(request, 'GET', '/api/me/summary', { token: session.token })
    const trips = await apiJson(request, 'GET', '/api/me/trips?size=100', { token: session.token })
    const events = await apiJson(request, 'GET', '/api/me/events?size=100', { token: session.token })

    await page.goto('/')
    await expect(page).toHaveURL(/\/cua-toi$/)
    await expectTitle(page, 'Tổng quan của tôi')
    await expect(page.getByText('Hồ sơ của tôi')).toBeVisible()
    await expect(page.getByText(summary.driver.full_name).first()).toBeVisible()
    await expect(page.getByText(summary.driver.license_number, { exact: false })).toBeVisible()
    await expect(page.getByText('Sự kiện gần đây')).toBeVisible()
    await expectChartBars(page, 5)
    await finish(page, errors, '18-cua-toi')

    await page.goto('/cua-toi/hanh-trinh')
    await expectTitle(page, 'Hành trình của tôi')
    await expect(page.locator('tbody tr')).toHaveCount(Math.min(20, trips.total))
    await finish(page, errors, '19-cua-toi-hanh-trinh')

    const trip = trips.items.find((item) => item.event_count > 0) || trips.items[0]
    await page.goto(`/cua-toi/hanh-trinh/${trip.id}`)
    await expectTitle(page, `Hành trình #${trip.id}`)
    await expect(page.getByTestId('trip-tape')).toBeVisible()
    await expect(page.getByTestId('trip-tape').locator('button')).toHaveCount(trip.event_count)
    await finish(page, errors, '20-cua-toi-hanh-trinh-chi-tiet')

    await page.goto('/cua-toi/su-kien')
    await expectTitle(page, 'Sự kiện của tôi')
    await expect(page.getByText(`${new Intl.NumberFormat('vi-VN').format(events.total)} sự kiện`, { exact: true })).toBeVisible()
    await expect(page.locator('tbody tr')).toHaveCount(Math.min(20, events.total))
    await page.getByLabel('Mức', { exact: true }).selectOption('2')
    await expect(page).toHaveURL(/level=2/)
    await waitReady(page)
    await expect.poll(async () => {
      const texts = await page.locator('tbody tr').allInnerTexts()
      return texts.length > 0 && texts.every((text) => text.includes('M2 · Cảnh báo'))
    }).toBe(true)
    await finish(page, errors, '21-cua-toi-su-kien')

    await page.locator('tbody tr').first().click()
    await expect(page).toHaveURL(/\/cua-toi\/su-kien\/\d+$/)
    await expect(page.getByText('Thông tin sự kiện')).toBeVisible()
    await expect(page.getByText('Xử lý sự kiện')).toHaveCount(0)
    await finish(page, errors, '22-cua-toi-su-kien-chi-tiet')

    const admin = await apiJson(request, 'POST', '/api/auth/login', { data: ACCOUNTS.admin })
    const driverOptions = await apiJson(request, 'GET', '/api/drivers/options', { token: admin.access_token })
    let foreign = null
    for (const option of driverOptions.filter((item) => item.id !== summary.driver.id)) {
      const eventPage = await apiJson(request, 'GET', `/api/events?driver_id=${option.id}&size=1`, { token: admin.access_token })
      if (eventPage.items.length > 0) {
        foreign = eventPage.items[0]
        break
      }
    }
    expect(foreign).toBeTruthy()
    expect(foreign.driver.id).not.toBe(summary.driver.id)
    const response = await request.get(`/api/events/${foreign.id}`, { headers: { Authorization: `Bearer ${session.token}` } })
    expect([403, 404]).toContain(response.status())
    const managerOnly = await request.get('/api/drivers', { headers: { Authorization: `Bearer ${session.token}` } })
    expect(managerOnly.status()).toBe(403)
  })
})
