import { expect } from '@playwright/test'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

export const SHOT_DIR = path.resolve('screenshots')
export const FIXTURE_DIR = path.resolve('tests', 'fixtures')
export const CLEANUP_FILE = path.join(os.tmpdir(), 'driveguard-e2e-cleanup.json')

fs.mkdirSync(SHOT_DIR, { recursive: true })

export const ACCOUNTS = {
  admin: { email: 'admin@driveguard.vn', password: 'Admin@123' },
  manager: { email: 'quanly@driveguard.vn', password: 'Quanly@123' },
  driver: { email: 'taixe01@driveguard.vn', password: 'Taixe@123' }
}

export const TEST_DEVICE_KEY = 'dgk_demo_002'

export function readFixture(name) {
  return fs.readFileSync(path.join(FIXTURE_DIR, name))
}

export function vietnamIso(offsetMs = 0) {
  return new Date(Date.now() + offsetMs + 7 * 3600000).toISOString().slice(0, 19)
}

export function shiftIso(isoText, offsetMs) {
  return new Date(Date.parse(`${isoText}Z`) + offsetMs).toISOString().slice(0, 19)
}

export function stamp() {
  return String(Date.now()).slice(-7)
}

export function recordCleanup(kind, value) {
  let state = {}
  try {
    state = JSON.parse(fs.readFileSync(CLEANUP_FILE, 'utf-8'))
  } catch {
    state = {}
  }
  state[kind] = [...(state[kind] || []), value]
  fs.writeFileSync(CLEANUP_FILE, JSON.stringify(state))
}

export async function apiJson(request, method, url, { token, deviceKey, data, multipart, expectStatus } = {}) {
  const headers = {}
  if (token) headers.Authorization = `Bearer ${token}`
  if (deviceKey) headers['X-Device-Key'] = deviceKey
  const response = await request.fetch(url, { method, headers, data, multipart })
  if (expectStatus !== undefined) {
    expect(response.status(), `${method} ${url}`).toBe(expectStatus)
  } else {
    expect(response.ok(), `${method} ${url} trả về ${response.status()}`).toBeTruthy()
  }
  const text = await response.text()
  return text ? JSON.parse(text) : null
}

export async function loginAs(page, request, account) {
  const body = await apiJson(request, 'POST', '/api/auth/login', { data: account })
  await page.addInitScript((token) => {
    try {
      if (window.sessionStorage.getItem('dg_e2e_seeded')) return
      window.localStorage.setItem('dg_token', token)
      window.sessionStorage.setItem('dg_e2e_seeded', '1')
    } catch {
      return
    }
  }, body.access_token)
  return { token: body.access_token, user: body.user }
}

export async function loginViaUi(page, account) {
  await page.goto('/dang-nhap')
  await page.getByLabel('Email').fill(account.email)
  await page.getByLabel('Mật khẩu').fill(account.password)
  await page.getByRole('button', { name: 'Đăng nhập' }).click()
  await expect(page).not.toHaveURL(/\/dang-nhap/)
}

export function watchErrors(page, { allow = [] } = {}) {
  const errors = []
  const allowed = (text) => allow.some((pattern) => pattern.test(text))
  page.on('console', (message) => {
    if (message.type() !== 'error') return
    const text = `${message.text()} ${message.location()?.url || ''}`.trim()
    if (!allowed(text)) errors.push(`console: ${text}`)
  })
  page.on('pageerror', (error) => {
    if (!allowed(error.message)) errors.push(`pageerror: ${error.message}`)
  })
  page.on('response', (response) => {
    if (response.url().includes('/api/') && response.status() >= 500) errors.push(`${response.status()} ${response.url()}`)
  })
  return errors
}

export async function expectTitle(page, text) {
  await expect(page.getByRole('heading', { level: 1, name: text, exact: true })).toBeVisible()
}

export async function waitReady(page) {
  await expect(page.getByText(/^Đang tải/)).toHaveCount(0)
}

export async function expectChartBars(page, minimum = 1) {
  await expect.poll(async () => page.locator('.recharts-bar-rectangle path, .recharts-bar-rectangle rect').count()).toBeGreaterThanOrEqual(minimum)
}

export async function shot(page, name, { fullPage = true } = {}) {
  await page.evaluate(() => document.fonts.ready)
  if (fullPage) await page.evaluate(() => window.scrollTo(0, 0))
  await page.waitForTimeout(600)
  await page.screenshot({ path: path.join(SHOT_DIR, `${name}.png`), fullPage, animations: 'disabled' })
}

export async function designViolations(page) {
  await page.evaluate(() => document.fonts.ready)
  return page.evaluate(() => {
    const palette = new Set([
      '22,32,42', '31,42,54', '91,104,117', '216,222,229', '238,241,244', '255,255,255',
      '29,95,168', '228,237,247', '46,125,79', '227,241,232', '183,121,31', '251,241,220',
      '196,85,26', '251,232,220', '180,35,24', '251,229,227', '138,148,160'
    ])
    const issues = new Set()
    const describe = (element) => {
      const className = typeof element.className === 'string' ? element.className : element.getAttribute('class') || ''
      return `${element.tagName.toLowerCase()}${className ? `.${className.trim().split(/\s+/).slice(0, 4).join('.')}` : ''}`
    }
    const parse = (value) => {
      const match = value.match(/^rgba?\(([^)]+)\)$/)
      if (!match) return null
      const parts = match[1].split(/[,\s/]+/).filter(Boolean).map(Number)
      return { rgb: parts.slice(0, 3).join(','), alpha: parts.length > 3 ? parts[3] : 1 }
    }
    const checkColor = (element, property, value) => {
      if (!value || value === 'none' || value === 'transparent') return
      if (value.startsWith('url(')) {
        issues.add(`${property} dùng url() tại ${describe(element)}`)
        return
      }
      const color = parse(value)
      if (!color || color.alpha === 0) return
      if (!palette.has(color.rgb)) issues.add(`${property} ${value} ngoài bảng màu tại ${describe(element)}`)
    }
    const floating = (element) => element.closest('[role="dialog"], [aria-live]')
    for (const element of document.querySelectorAll('body *')) {
      if (['SCRIPT', 'STYLE', 'LINK', 'META', 'NOSCRIPT', 'BR', 'OPTION'].includes(element.tagName)) continue
      const style = getComputedStyle(element)
      if (style.display === 'none') continue
      if (style.backgroundImage && style.backgroundImage.includes('gradient')) issues.add(`gradient tại ${describe(element)}`)
      if (style.boxShadow && style.boxShadow !== 'none' && !floating(element)) issues.add(`shadow tại ${describe(element)}`)
      checkColor(element, 'color', style.color)
      checkColor(element, 'background', style.backgroundColor)
      for (const side of ['Top', 'Right', 'Bottom', 'Left']) {
        if (style[`border${side}Style`] !== 'none' && parseFloat(style[`border${side}Width`]) > 0) {
          checkColor(element, `border-${side.toLowerCase()}`, style[`border${side}Color`])
        }
      }
      if (element instanceof SVGElement) {
        const shape = ['path', 'rect', 'circle', 'ellipse', 'polygon', 'text', 'tspan'].includes(element.tagName.toLowerCase())
        const stroked = shape || ['line', 'polyline'].includes(element.tagName.toLowerCase())
        const hiddenDefinition = element.closest('defs, clipPath, mask, pattern, symbol')
        if (!hiddenDefinition && shape) checkColor(element, 'fill', style.fill)
        if (!hiddenDefinition && stroked) checkColor(element, 'stroke', style.stroke)
      } else {
        const hasText = [...element.childNodes].some((node) => node.nodeType === 3 && node.textContent.trim())
        if (hasText && !style.fontFamily.startsWith('"Be Vietnam Pro"')) issues.add(`font ${style.fontFamily} tại ${describe(element)}`)
      }
    }
    if (document.querySelector('linearGradient, radialGradient')) issues.add('có phần tử SVG gradient')
    const fontLoaded = [...document.fonts].some((face) => face.family.replace(/"/g, '') === 'Be Vietnam Pro' && face.status === 'loaded')
    if (!fontLoaded) issues.add('font Be Vietnam Pro chưa được tải')
    return [...issues].slice(0, 25)
  })
}

export async function expectNoHorizontalOverflow(page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow, 'trang bị tràn ngang').toBeLessThanOrEqual(1)
}
