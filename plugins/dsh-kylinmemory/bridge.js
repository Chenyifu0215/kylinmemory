import { existsSync } from 'node:fs'
import path from 'node:path'
import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'

const worker = fileURLToPath(new URL('./worker.py', import.meta.url))

function interpreter(python) {
  if (process.platform !== 'win32') return [python || 'python3', []]
  const flags = ['-S', '-B']
  if (python) return [python, flags]
  // Only search absolute PATH entries. DSH may be running inside an unrelated project.
  const dirs = (process.env.PATH || '').split(';').map(d => d.replace(/^"|"$/g, ''))
    .filter(d => path.isAbsolute(d))
  for (const name of ['py.exe', 'python.exe']) {
    const exe = dirs.map(d => path.join(d, name)).find(file => existsSync(file))
    if (exe) return [exe, name === 'py.exe' ? ['-3', ...flags] : flags]
  }
  return [null, []]
}

// One ordered JSONL stream. Timed-out reads are ignored, never attached to a later turn.
export class Bridge {
  constructor(python, home, warn) {
    this.python = python
    this.home = home
    this.warn = warn
    this.pending = new Map()
    this.sequence = 0
    this.stopped = false
    this.retryAt = 0
  }

  start() {
    if (this.stopped || this.child || Date.now() < this.retryAt) return
    const [exe, flags] = interpreter(this.python)
    if (!exe) {
      this.retryAt = Date.now() + 3000
      this.warn('Install standard Windows x64 Python 3.11+ with py.exe or python.exe on PATH')
      return
    }
    const proc = spawn(exe, [...flags, '-I', '-u', '-X', 'utf8', worker, this.home],
      { windowsHide: true, stdio: ['pipe', 'pipe', 'ignore'] })
    this.child = proc
    this.ready = false
    const fail = () => {
      if (this.child !== proc) return
      this.child = null
      this.retryAt = Date.now() + 3000
      for (const { finish } of this.pending.values()) finish(null)
      if (!this.stopped) this.warn('worker unavailable; check Python 3.11+ x64 and network on first start, then run kylinmemory.cmd --self-test')
      if (proc.exitCode === null) proc.kill()
    }
    proc.once('error', fail)
    proc.once('close', fail)
    proc.stdin.on('error', fail)
    const lines = createInterface({ input: proc.stdout, crlfDelay: Infinity })
    lines.on('error', fail)
    lines.on('line', line => {
      if (proc !== this.child) return
      let reply
      try { reply = JSON.parse(line) } catch { return }
      if (reply?.ready === true) {
        this.ready = true
        for (const request of this.pending.values()) request.onReady()
        return
      }
      const pending = this.pending.get(reply?.id)
      if (reply.call) {
        // Bind model access to the originating request and worker generation.
        const respond = result => {
          if (proc === this.child && !this.stopped && proc.stdin.writable) {
            proc.stdin.write(JSON.stringify({ id: reply.id, call: reply.call, result }) + '\n')
          }
        }
        if (!pending?.run) return respond(null)
        Promise.resolve().then(() => pending.run(reply.task, pending.signal))
          .then(respond, () => respond(null))
        return
      }
      if (!pending) return
      if (reply.error) this.warn('worker error: ' + reply.error)
      pending.finish(reply.result ?? null)
    })
  }

  async request(method, params, timeout = 1000, run = null) {
    this.start()
    const proc = this.child
    if (this.stopped || !proc || this.pending.size >= 64 || proc.stdin.writableNeedDrain) return null
    const id = ++this.sequence
    return new Promise(resolve => {
      const controller = new AbortController()
      const finish = result => {
        controller.abort()
        clearTimeout(timer)
        this.pending.delete(id)
        resolve(result)
      }
      const expire = () => {
        finish(null)
        if (method !== 'context' && method !== 'process' && proc === this.child) proc.kill()
      }
      // Keep foreground recall bounded. Background writes can wait for first-run pip.
      const waitForSetup = !this.ready && method !== 'context'
      let timer = setTimeout(expire, waitForSetup ? 600000 : timeout)
      const onReady = () => {
        if (!waitForSetup) return
        clearTimeout(timer)
        timer = setTimeout(expire, timeout)
      }
      this.pending.set(id, { finish, run, signal: controller.signal, onReady })
      proc.stdin.write(JSON.stringify({ id, method, params }) + '\n')
    })
  }

  close() {
    this.stopped = true
    const proc = this.child
    if (!proc) return
    for (const { finish } of this.pending.values()) finish(null)
    proc.stdin.end()
    const timer = setTimeout(() => proc.kill(), 5000)
    timer.unref()
    proc.once('close', () => clearTimeout(timer))
  }
}
