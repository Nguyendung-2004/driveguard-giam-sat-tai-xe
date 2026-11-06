import { test, expect } from '@playwright/test'
import { ACCOUNTS, designViolations, expectTitle, loginViaUi, shot, waitReady, watchErrors } from './support/helpers.js'

test.describe('Xác thực và phân quyền', () => {
  test('trang đăng nhập báo lỗi tiếng Việt khi thiếu hoặc sai thông tin', async ({ page }) => {
    const errors = watchErrors(page, { allow: [/status of 401/] })
    await page.goto('/dang-nhap')
    await expect(page.getByRole('heading', { name: 'Đăng nhập', exact: true })).toBeVisible()
    await expect(page.getByText('Phát hiện tài xế buồn ngủ, mất tập trung ngay khi xe đang chạy.')).toBeVisible()
    await expect(page.getByTestId('trip-tape')).toBeVisible()
    await shot(page, '01-dang-nhap')
    expect(await designViolations(page)).toEqual([])

    await page.getByRole('button', { name: 'Đăng nhập' }).click()
    await expect(page.getByRole('alert')).toHaveText('Nhập email và mật khẩu để đăng nhập.')

    await page.getByLabel('Email').fill(ACCOUNTS.admin.email)
    await page.getByLabel('Mật khẩu').fill('SaiMatKhau@1')
    await page.getByRole('button', { name: 'Đăng nhập' }).click()
    await expect(page.getByRole('alert')).toContainText('Email hoặc mật khẩu không đúng')
    await expect(page).toHaveURL(/\/dang-nhap$/)
    expect(await page.evaluate(() => localStorage.getItem('dg_token'))).toBeNull()
    await shot(page, '02-dang-nhap-loi')
    expect(errors).toEqual([])
  })

  test('chưa đăng nhập bị chuyển về trang đăng nhập và quay lại đúng trang sau khi đăng nhập', async ({ page }) => {
    const errors = watchErrors(page)
    await page.goto('/thiet-bi')
    await expect(page).toHaveURL(/\/dang-nhap$/)
    await page.getByLabel('Email').fill(ACCOUNTS.admin.email)
    await page.getByLabel('Mật khẩu').fill(ACCOUNTS.admin.password)
    await page.getByRole('button', { name: 'Đăng nhập' }).click()
    await expect(page).toHaveURL(/\/thiet-bi$/)
    await expectTitle(page, 'Thiết bị biên')
    expect(errors).toEqual([])
  })

  test('quản trị viên vào layout quản lý có nhóm Hệ thống rồi đăng xuất', async ({ page }) => {
    const errors = watchErrors(page)
    await loginViaUi(page, ACCOUNTS.admin)
    await expect(page).toHaveURL(/\/tong-quan$/)
    await expectTitle(page, 'Tổng quan')
    const nav = page.getByRole('navigation', { name: 'Điều hướng chính' })
    await expect(nav).toBeVisible()
    await expect(nav.getByText('Hệ thống')).toBeVisible()
    await expect(nav.getByRole('link', { name: 'Người dùng' })).toBeVisible()
    await expect(nav.getByRole('link', { name: 'Cấu hình ngưỡng' })).toBeVisible()
    await expect(page.getByRole('banner').getByText('Quản trị viên')).toBeVisible()
    await waitReady(page)

    await page.getByRole('button', { name: 'Đăng xuất' }).click()
    await expect(page).toHaveURL(/\/dang-nhap$/)
    await expect(page.getByRole('heading', { name: 'Đăng nhập', exact: true })).toBeVisible()
    expect(await page.evaluate(() => localStorage.getItem('dg_token'))).toBeNull()
    await page.goto('/su-kien')
    await expect(page).toHaveURL(/\/dang-nhap$/)
    expect(errors).toEqual([])
  })

  test('quản lý đội xe không thấy nhóm Hệ thống và bị chặn khỏi trang chỉ dành cho quản trị viên', async ({ page }) => {
    const errors = watchErrors(page)
    await loginViaUi(page, ACCOUNTS.manager)
    await expect(page).toHaveURL(/\/tong-quan$/)
    const nav = page.getByRole('navigation', { name: 'Điều hướng chính' })
    await expect(nav.getByRole('link', { name: 'Giám sát trực tiếp' })).toBeVisible()
    await expect(nav.getByRole('link', { name: 'Người dùng' })).toHaveCount(0)
    await expect(nav.getByRole('link', { name: 'Cấu hình ngưỡng' })).toHaveCount(0)
    await expect(page.getByRole('banner').getByText('Quản lý đội xe')).toBeVisible()
    await waitReady(page)
    await shot(page, '23-quan-ly-tong-quan')

    await page.goto('/nguoi-dung')
    await expect(page).toHaveURL(/\/tong-quan$/)
    await page.goto('/cai-dat')
    await expect(page).toHaveURL(/\/tong-quan$/)
    await page.goto('/cua-toi')
    await expect(page).toHaveURL(/\/tong-quan$/)
    await waitReady(page)
    expect(errors).toEqual([])
  })

  test('tài xế vào cổng tài xế, không vào được trang quản lý, rồi đăng xuất', async ({ page }) => {
    const errors = watchErrors(page)
    await loginViaUi(page, ACCOUNTS.driver)
    await expect(page).toHaveURL(/\/cua-toi$/)
    await expectTitle(page, 'Tổng quan của tôi')
    await expect(page.getByRole('navigation', { name: 'Điều hướng cổng tài xế' })).toBeVisible()
    await expect(page.getByRole('navigation', { name: 'Điều hướng chính' })).toHaveCount(0)
    await expect(page.getByText('Cổng tài xế')).toBeVisible()
    await waitReady(page)

    for (const target of ['/nguoi-dung', '/tong-quan', '/giam-sat', '/cai-dat', '/su-kien']) {
      await page.goto(target)
      await expect(page).toHaveURL(/\/cua-toi$/)
      await expectTitle(page, 'Tổng quan của tôi')
    }
    await waitReady(page)

    await page.getByRole('button', { name: 'Đăng xuất' }).click()
    await expect(page).toHaveURL(/\/dang-nhap$/)
    expect(await page.evaluate(() => localStorage.getItem('dg_token'))).toBeNull()
    expect(errors).toEqual([])
  })
})
