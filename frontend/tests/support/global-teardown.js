import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

export default async function globalTeardown() {
  const here = path.dirname(fileURLToPath(import.meta.url))
  const root = path.resolve(here, '..', '..', '..')
  const python = path.join(root, '.venv', 'Scripts', 'python.exe')
  const stateFile = path.join(os.tmpdir(), 'driveguard-e2e-cleanup.json')
  if (!fs.existsSync(python)) {
    console.warn('Không tìm thấy .venv python, bỏ qua dọn dữ liệu kiểm thử.')
    return
  }
  const result = spawnSync(python, [path.join(here, 'cleanup_e2e.py'), stateFile], {
    cwd: path.join(root, 'backend'),
    encoding: 'utf-8',
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' }
  })
  if (result.stdout) console.log(result.stdout.trim())
  if (result.status !== 0) console.error(result.stderr)
  fs.rmSync(stateFile, { force: true })
}
