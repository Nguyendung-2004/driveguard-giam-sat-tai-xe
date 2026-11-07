import { test, expect } from '@playwright/test'
import {
  ACCOUNTS,
  designViolations,
  expectChartBars,
  expectNoHorizontalOverflow,
  expectTitle,
  loginAs,
  shot,
  waitReady,
  watchErrors
} from './support/helpers.js'

async function finish(page, errors, name) {
  await waitReady(page)
  await expectNoHorizontalOverflow(page)
  await shot(page, name)
  expect(await designViolations(page)).toEqual([])
  expect(errors).toEqual([])
}

test.describe('Giao diện điện thoại 390px', () => {
  test('60-61 tổng quan và menu điều hướng', async ({ page, request }) => {
    const errors = watchErrors(page)
    await loginAs(page, request, ACCOUNTS.admin)
    await page.goto('/tong-quan')
    await expectTitle(page, 'Tổng quan')
    await expect(page.getByRole('navigation', { name: 'Điều hướng chính' })).toBeHidden()
    await expect(page.getByTestId('trip-tape').first()).toBeVisible()
    await expectChartBars(page, 5)
    await finish(page, errors, '60-dien-thoai-tong-quan')

    await page.getByRole('button', { name: 'Mở menu' }).click()
    const nav = page.getByRole('navigation', { name: 'Điều hướng chính' })
    await expect(nav).toBeVisible()
    await page.screenshot({ path: 'screenshots/61-dien-thoai-menu.png', animations: 'disabled' })
    expect(await designViolations(page)).toEqual([])
    await nav.getByRole('link', { name: 'Sự kiện' }).click()
    await expect(page).toHaveURL(/\/su-kien$/)
    await expect(nav).toBeHidden()
  })

  test('62 giám sát trực tiếp', async ({ page, request }) => {
    const errors = watchErrors(page)
    await loginAs(page, request, ACCOUNTS.admin)
    await page.goto('/giam-sat')
    await expectTitle(page, 'Giám sát trực tiếp')
    await expect(page.getByTestId('live-vehicle-card').first()).toBeVisible()
    await expect(page.getByText('Luồng sự kiện')).toBeVisible()
    await finish(page, errors, '62-dien-thoai-giam-sat')
  })

  test('63 sự kiện', async ({ page, request }) => {
    const errors = watchErrors(page)
    await loginAs(page, request, ACCOUNTS.admin)
    await page.goto('/su-kien')
    await expectTitle(page, 'Sự kiện')
    await expect(page.locator('tbody tr').first()).toBeVisible()
    await finish(page, errors, '63-dien-thoai-su-kien')
  })

  test('64 cổng tài xế', async ({ page, request }) => {
    const errors = watchErrors(page)
    await loginAs(page, request, ACCOUNTS.driver)
    await page.goto('/cua-toi')
    await expectTitle(page, 'Tổng quan của tôi')
    await expect(page.getByRole('navigation', { name: 'Điều hướng cổng tài xế' })).toBeVisible()
    await expect(page.getByText('Hồ sơ của tôi')).toBeVisible()
    await expectChartBars(page, 5)
    await finish(page, errors, '64-dien-thoai-cua-toi')
  })
})
