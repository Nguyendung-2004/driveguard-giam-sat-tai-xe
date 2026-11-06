import { test, expect } from '@playwright/test'
import {
  ACCOUNTS,
  TEST_DEVICE_KEY,
  apiJson,
  designViolations,
  expectTitle,
  loginAs,
  readFixture,
  recordCleanup,
  shiftIso,
  shot,
  vietnamIso,
  waitReady,
  watchErrors
} from './support/helpers.js'

function heartbeat(request, body) {
  return apiJson(request, 'POST', '/api/device/heartbeat', {
    deviceKey: TEST_DEVICE_KEY,
    data: { model_version: '1.0.0', fps: 24.6, latency_ms: 38.2, captured_at: vietnamIso(), ...body }
  })
}

test.describe('Giám sát trực tiếp theo thời gian thực', () => {
  test('thiết bị DG-EDGE-002 gửi hành trình, heartbeat mức 3, khung hình và sự kiện có ảnh', async ({ page, request }) => {
    test.setTimeout(150000)
    const errors = watchErrors(page)
    await loginAs(page, request, ACCOUNTS.admin)
    const config = await apiJson(request, 'GET', '/api/device/config', { deviceKey: TEST_DEVICE_KEY })
    expect(config.device.device_code).toBe('DG-EDGE-002')
    const plate = config.vehicle.plate_number

    await page.goto('/giam-sat')
    await expectTitle(page, 'Giám sát trực tiếp')
    await expect(page.getByText('Đang nhận dữ liệu thời gian thực')).toBeVisible()
    const card = page.getByTestId('live-vehicle-card').filter({ hasText: plate })
    await expect(card).toBeVisible()

    let tripId = null
    try {
      const trip = await apiJson(request, 'POST', '/api/device/trips/start', { deviceKey: TEST_DEVICE_KEY, data: {}, expectStatus: 201 })
      tripId = trip.id
      recordCleanup('trips', trip.id)
      expect(trip.status).toBe('ongoing')
      await expect(card.getByRole('link', { name: /^Hành trình/ })).toBeVisible()
      await expect(card).toContainText(config.driver.full_name)

      await heartbeat(request, { trip_id: trip.id, state: 'normal', active_alerts: [], face_detected: true, ear: 0.29, mar: 0.05, perclos: 0.03, yaw: 2.4, pitch: -1.2 })
      await expect(card).toHaveAttribute('data-state', 'normal')
      await expect(card).toContainText('Bình thường')
      await expect(card).toHaveClass(/border-l-safe/)

      await heartbeat(request, {
        trip_id: trip.id,
        state: 'level3',
        active_alerts: [{ event_type: 'drowsiness', level: 3 }],
        face_detected: true,
        ear: 0.12,
        mar: 0.07,
        perclos: 0.41,
        yaw: 4.1,
        pitch: -8.0
      })
      await expect(card).toHaveAttribute('data-state', 'level3')
      await expect(card).toHaveClass(/border-l-red/)
      await expect(card).toContainText('Nguy hiểm')
      await expect(card.locator('li').filter({ hasText: 'Buồn ngủ' })).toBeVisible()
      await expect(card).toContainText('0,12')
      await expect(card).toContainText('41')
      await expect(page.getByRole('tab', { name: /Đang cảnh báo/ })).toContainText(/[1-9]/)

      const frame = await apiJson(request, 'POST', '/api/device/frame', {
        deviceKey: TEST_DEVICE_KEY,
        multipart: { frame: { name: 'frame.jpg', mimeType: 'image/jpeg', buffer: readFixture('frame.jpg') } }
      })
      expect(frame.ok).toBe(true)
      const liveImage = card.getByRole('img', { name: `Khung hình trực tiếp xe ${plate}` })
      await expect(liveImage).toBeVisible()
      await expect.poll(async () => liveImage.evaluate((node) => node.naturalWidth)).toBeGreaterThan(0)
      await expect(card).toContainText('TRỰC TIẾP')

      const clientEventId = `e2e-live-${Date.now()}`
      const event = await apiJson(request, 'POST', '/api/device/events', {
        deviceKey: TEST_DEVICE_KEY,
        expectStatus: 201,
        multipart: {
          payload: JSON.stringify({
            client_event_id: clientEventId,
            trip_id: trip.id,
            event_type: 'drowsiness',
            level: 3,
            confidence: 0.93,
            duration_seconds: 3.4,
            started_at: shiftIso(trip.started_at, 1000),
            metrics: { ear: 0.12, perclos: 0.41, eye_closed_prob: 0.95 }
          }),
          snapshot: { name: 'snapshot.jpg', mimeType: 'image/jpeg', buffer: readFixture('snapshot.jpg') }
        }
      })
      expect(event.snapshot_url).toMatch(/^\/uploads\/snapshots\//)

      const toast = page.getByRole('alert').filter({ hasText: plate })
      await expect(toast).toBeVisible()
      await expect(toast).toContainText('M3 · Nguy hiểm: Buồn ngủ')
      await expect(toast).toContainText(config.driver.full_name)
      await expect(toast.getByRole('button', { name: 'Xem chi tiết sự kiện' })).toBeVisible()
      await expect(toast).toHaveClass(/border-l-red/)
      const feedFirst = page.getByTestId('live-feed').locator('li').first()
      await expect(feedFirst).toContainText('Buồn ngủ')
      await expect(feedFirst).toContainText(plate)
      await expect(card.locator('footer')).toContainText('Buồn ngủ')
      await shot(page, '50-giam-sat-realtime-muc-3')
      expect(await designViolations(page)).toEqual([])

      const duplicate = await request.post('/api/device/events', {
        headers: { 'X-Device-Key': TEST_DEVICE_KEY },
        multipart: { payload: JSON.stringify({ client_event_id: clientEventId, trip_id: trip.id, event_type: 'drowsiness', level: 3 }) }
      })
      expect(duplicate.status()).toBe(200)
      expect((await duplicate.json()).id).toBe(event.id)

      await expect(toast).toBeHidden({ timeout: 12000 })

      const ended = await apiJson(request, 'POST', `/api/device/trips/${trip.id}/end`, { deviceKey: TEST_DEVICE_KEY })
      expect(ended.status).toBe('completed')
      tripId = null
      await heartbeat(request, { trip_id: null, state: 'normal', active_alerts: [], face_detected: true, ear: 0.3, mar: 0.05, perclos: 0.02, yaw: 1.0, pitch: 0.0 })
      await expect(card).toContainText('Không có hành trình')
      await expect(card).toHaveAttribute('data-state', 'normal')
      await shot(page, '51-giam-sat-ket-thuc-hanh-trinh')

      await page.getByTestId('live-feed').getByRole('link').first().click()
      await expect(page).toHaveURL(new RegExp(`/su-kien/${event.id}$`))
      await expectTitle(page, `Sự kiện #${event.id}`)
      const snapshot = page.getByRole('img', { name: /Khung hình sự kiện/ })
      await expect(snapshot).toBeVisible()
      await expect.poll(async () => snapshot.evaluate((node) => node.naturalWidth)).toBeGreaterThan(0)
      await expect(page.getByTestId('trip-tape').locator('button')).toHaveCount(1)
      await expect(page.getByText('M3 · Nguy hiểm').first()).toBeVisible()
      await waitReady(page)
      await shot(page, '52-su-kien-muc-3-tu-thiet-bi')
    } finally {
      if (tripId) await request.post(`/api/device/trips/${tripId}/end`, { headers: { 'X-Device-Key': TEST_DEVICE_KEY } })
    }
    expect(errors).toEqual([])
  })
})
