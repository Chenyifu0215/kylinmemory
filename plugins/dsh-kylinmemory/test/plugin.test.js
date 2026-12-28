import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { once } from 'node:events'
import { attach } from '../index.js'
import { Bridge } from '../bridge.js'

function host(bridge) {
  const handlers = {}
  attach({ on(event, fn) { handlers[event] = fn } }, bridge, () => {})
  return {
    enter(session, query, turn = 1, signal = new AbortController().signal) {
      const messages = [user(query)]
      return handlers['agent/pre-step']({ agent: { session }, turn, messages, signal },
        async () => ({ kind: 'enter', messages, startsRequestSeries: true }))
    },
    log(session, type, data) { handlers['session/event'](session, { type, data }) },
    release(session) { handlers['session/disposed'](session) },
  }
}

const user = text => ({ role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text }] })
const session = (id, cwd = 'C:\\demo') => ({ id, header: { cwd } })
const assistant = text => ({ turn: 1, message: { content: [
  { type: 'reasoning', text: 'private' }, { type: 'text', text },
] } })

test('only completed user turns are saved and recall is never recaptured', async () => {
  const calls = []
  const hook = host({ async request(method, params) { calls.push({ method, params }); return 'remember' } })
  const s = session('chat')
  const decision = await hook.enter(s, 'hello')
  assert.equal(decision.startsRequestSeries, true)
  assert.equal(decision.messages[0].source.form, 'recall')
  assert.equal(decision.messages[1].source.kind, 'user')
  assert.equal((await hook.enter(s, 'hello')).messages.length, 1)
  for (const msg of decision.messages) hook.log(s, 'user/message', msg)
  hook.log(s, 'tool/result', { content: 'ignore' })
  hook.log(s, 'assistant/message', assistant('progress'))
  hook.log(s, 'assistant/message', assistant('final'))
  hook.log(s, 'turn/end', { turn: 1, reason: { kind: 'completed' } })
  hook.log(s, 'turn/end', { turn: 1, reason: { kind: 'completed' } })
  assert.deepEqual(calls.map(r => r.method), ['context', 'observe'])
  assert.equal(calls[1].params.user, 'hello')
  assert.equal(calls[1].params.assistant, 'final')
  await hook.enter(s, 'cancel', 2)
  hook.log(s, 'user/message', user('cancel'))
  hook.log(s, 'turn/end', { turn: 2, reason: { kind: 'aborted' } })
  assert.equal(calls.length, 3)
})

test('subagents, missing workspace and aborts do not access memory', async () => {
  let calls = 0
  const safe = host({ async request() { calls++; return 'memory' } })
  for (const s of [{ id: '1', header: {} }, { id: '2', header: { origin: 'subagent', cwd: '/demo' } }]) {
    assert.equal((await safe.enter(s, 'hi')).messages.length, 1)
  }
  await safe.enter(session('main'), 'hi', 1, AbortSignal.abort())
  assert.equal(calls, 0)
})

test('a failed recall leaves the original prompt intact', async () => {
  const hook = host({ async request() { throw new Error('simulated failure') } })
  const decision = await hook.enter(session('failed'), 'hi')
  assert.deepEqual(decision.messages, [user('hi')])
})

test('JSONL survives session changes, isolates workspaces and restarts after child exit', async t => {
  const python = process.env.KYLIN_TEST_PYTHON
  assert.ok(python, 'Set KYLIN_TEST_PYTHON to the installed Python executable')
  const home = await mkdtemp(join(tmpdir(), 'kylin dsh-'))
  const warnings = []
  const bridge = new Bridge(python, home, message => warnings.push(message))
  t.after(async () => {
    const closed = bridge.child && once(bridge.child, 'close')
    bridge.close()
    await closed
    await rm(home, { recursive: true, force: true })
  })
  const ids = { workspace: 'a'.repeat(64), session: '1'.repeat(64) }
  const status = await bridge.request('status', ids, 30000)
  assert.equal(status.l0, 0)
  const hook = host(bridge)
  const first = session('first')
  await hook.enter(first, '星桥项目首选 PostgreSQL')
  hook.log(first, 'user/message', user('星桥项目首选 PostgreSQL'))
  hook.log(first, 'assistant/message', assistant('收到'))
  hook.log(first, 'turn/end', { turn: 1, reason: { kind: 'completed' } })
  hook.release(first)
  assert.ok(await bridge.request('status', ids, 30000))
  const second = await hook.enter(session('second', 'c:\\DEMO'), '星桥项目选了什么？')
  assert.match(second.messages[0].content[0].text, /PostgreSQL/)
  assert.equal((await hook.enter(session('other', 'D:\\demo'), '星桥项目')).messages.length, 1)
  const exited = once(bridge.child, 'close')
  bridge.child.kill()
  await exited
  assert.equal(warnings.length, 1)
  assert.match(warnings[0], /worker unavailable/)
  assert.equal(await bridge.request('status', ids), null)
  bridge.retryAt = 0
  assert.ok(await bridge.request('status', ids, 30000))
  const third = await hook.enter(session('third'), '星桥项目')
  assert.match(third.messages[0].content[0].text, /PostgreSQL/)
})
