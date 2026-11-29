import path from 'node:path'
import { test, expect } from '@playwright/test'
import { ACCOUNTS, FIXTURE_DIR, designViolations, expectNoHorizontalOverflow, expectTitle, loginAs, shot, watchErrors } from './support/helpers.js'

const CAMERA_FEED = path.join(FIXTURE_DIR, 'analysis-camera.mjpeg')

test.use({
  permissions: ['camera'],
  launchOptions: { args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${CAMERA_FEED}`] }
})

test.describe('Phân tích thử ảnh, video và camera', () => {
  test('ảnh: phát hiện điện thoại và đồ uống trên ảnh tài xế thật', async ({ page, request }) => {
    test.setTimeout(150000)
    const errors = watchErrors(page)
    await loginAs(page, request, ACCOUNTS.manager)
    await page.goto('/phan-tich')
    await expectTitle(page, 'Phân tích thử')
    await expect(page.getByRole('link', { name: 'Phân tích thử' })).toBeVisible()
    await expect(page.getByRole('tab', { name: 'Hình ảnh' })).toHaveAttribute('aria-selected', 'true')
    await shot(page, '70-phan-tich-anh-trong')

    await page.getByTestId('image-input').setInputFiles([path.join(FIXTURE_DIR, 'analysis-phone.jpg'), path.join(FIXTURE_DIR, 'analysis-drink.jpg')])
    await expect(page.getByText('2 ảnh · 2 ảnh có hành vi nguy hiểm')).toBeVisible({ timeout: 90000 })
    await page.getByRole('button', { name: 'Xem kết quả analysis-phone.jpg' }).click()
    await expect(page.getByText('Phát hiện hành vi nguy hiểm', { exact: true })).toBeVisible()
    await expect(page.getByAltText('Kết quả phân tích analysis-phone.jpg')).toBeVisible()
    await expect(page.getByText(/^Điện thoại 0,\d\d/)).toBeVisible()
    await expect(page.getByText(/^Không tính mắt nhắm:/)).toBeVisible()
    await expect(page.getByText(/dms_objects 2\.0\.0/)).toBeVisible()
    await shot(page, '71-phan-tich-anh-dien-thoai')
    await page.getByRole('button', { name: 'Xem kết quả analysis-drink.jpg' }).click()
    await expect(page.getByText(/^Đồ uống 0,\d\d/)).toBeVisible()
    await shot(page, '72-phan-tich-anh-do-uong')
    expect(await designViolations(page)).toEqual([])
    expect(errors).toEqual([])
  })

  test('video: chạy pipeline thiết bị biên và tổng kết sự kiện', async ({ page, request }) => {
    test.setTimeout(180000)
    const errors = watchErrors(page)
    await loginAs(page, request, ACCOUNTS.manager)
    await page.goto('/phan-tich')
    await page.getByRole('tab', { name: 'Video' }).click()
    await page.getByTestId('video-input').setInputFiles(path.join(FIXTURE_DIR, 'analysis-clip.mp4'))
    await expect(page.getByText(/analysis-clip\.mp4 · 0,5 MB/)).toBeVisible()
    await page.getByLabel('Tốc độ phát').selectOption('1')
    await page.getByRole('button', { name: 'Phân tích video' }).click()
    await expect(page.getByAltText('Khung video đang phân tích')).toBeVisible({ timeout: 60000 })
    await expect(page.getByRole('heading', { name: 'Cảnh báo đang bật' })).toBeVisible()
    await expect(page.getByText('Nguy hiểm', { exact: true }).first()).toBeVisible({ timeout: 30000 })
    await shot(page, '73-phan-tich-video-dang-chay')
    await expect(page.getByText('Tổng kết video')).toBeVisible({ timeout: 90000 })
    await expect(page.getByAltText(/Khung minh chứng Buồn ngủ/).first()).toBeVisible()
    await shot(page, '74-phan-tich-video-tong-ket')
    expect(await designViolations(page)).toEqual([])
    expect(errors).toEqual([])
  })

  test.describe('camera', () => {
    test('camera: gửi khung từ trình duyệt, nhận khung đã phân tích và tổng kết phiên', async ({ page, request }) => {
      test.setTimeout(150000)
      const errors = watchErrors(page)
      await loginAs(page, request, ACCOUNTS.manager)
      await page.goto('/phan-tich')
      await page.getByRole('tab', { name: 'Camera trực tiếp' }).click()
      await page.getByRole('button', { name: 'Tắt âm cảnh báo' }).click()
      await page.getByRole('button', { name: 'Mở camera' }).click()
      await expect(page.getByAltText('Khung camera đang phân tích')).toBeVisible({ timeout: 60000 })
      await expect.poll(async () => Number((await page.getByText(/^\d+,\d$/).first().textContent()).replace(',', '.')), { timeout: 30000 }).toBeGreaterThan(3)
      await expect(page.getByText(/^(Bình thường|Nhắc nhở|Cảnh báo|Nguy hiểm)$/).first()).toBeVisible({ timeout: 30000 })
      await shot(page, '75-phan-tich-camera-truc-tiep')
      await page.getByRole('button', { name: 'Dừng camera' }).click()
      await expect(page.getByText(/^Sự kiện trong phiên/)).toBeVisible({ timeout: 30000 })
      await expect(page.getByRole('button', { name: 'Mở camera' })).toBeVisible()
      expect(await designViolations(page)).toEqual([])
      expect(errors).toEqual([])
    })
  })

  test('điện thoại: trang phân tích không tràn ngang', async ({ page, request }) => {
    test.setTimeout(120000)
    await page.setViewportSize({ width: 390, height: 844 })
    await loginAs(page, request, ACCOUNTS.manager)
    await page.goto('/phan-tich')
    await page.getByTestId('image-input').setInputFiles(path.join(FIXTURE_DIR, 'analysis-phone.jpg'))
    await expect(page.getByText('Phát hiện hành vi nguy hiểm', { exact: true })).toBeVisible({ timeout: 90000 })
    await expectNoHorizontalOverflow(page)
    await shot(page, '76-phan-tich-dien-thoai')
  })
})
