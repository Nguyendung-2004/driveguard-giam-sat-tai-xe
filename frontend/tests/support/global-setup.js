import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

export default async function globalSetup() {
  fs.rmSync(path.join(os.tmpdir(), 'driveguard-e2e-cleanup.json'), { force: true })
}
