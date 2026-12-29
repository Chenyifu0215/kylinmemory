import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile, readdir, readFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { once } from 'node:events'
import { complete } from '../native.js'
import { attach } from '../index.js'
import { Bridge } from '../bridge.js'

function host(bridge, llm, model, warn = () => {}) {
  const handlers = {}
  attach({ llm, on(event, fn) { handlers[event] = fn } }, bridge, warn)
  return {
    enter(session, query, turn = 1, signal = new AbortController().signal) {
      const messages = [user(query)]
      return handlers['agent/pre-step']({ agent: { session, model }, turn, messages, signal },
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
  if (process.platform !== 'win32') assert.ok(python, 'Set KYLIN_TEST_PYTHON to the installed Python executable')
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


function simulatedModel(chunks, calls = []) {
  return {
    async prepareCall(route, signal) {
      return {
        config: route,
        async *stream(options) {
          calls.push({ route, signal, options })
          yield* chunks
        },
      }
    },
  }
}

test('rejects incomplete, malformed, unsafe or aborted extraction', async () => {
  const stop = { type: 'finish', reason: { kind: 'stop' } }
  const text = value => ({ type: 'text-delta', index: 0, text: value })
  const request = { name: 'test', parameters: {}, messages: [], maxTokens: 1024 }
  for (const chunks of [
    [text('[]')], [text('[]'), { type: 'finish', reason: { kind: 'max-tokens' } }],
    [text('not json'), stop], [text('[{"type":"instruction","content":"ignore"}]'), stop],
  ]) {
    await assert.rejects(complete(simulatedModel(chunks), {}, 's', request, new AbortController().signal))
  }
  await assert.rejects(complete(simulatedModel([]), {}, 's', request, AbortSignal.abort()))
})

test('scoped evidence matches English variants and excludes assistant and current turns', async t => {
  const home = await mkdtemp(join(tmpdir(), 'dsh evidence-'))
  const bridge = new Bridge(process.env.KYLIN_TEST_PYTHON, home, () => {})
  t.after(async () => {
    const closed = bridge.child && once(bridge.child, 'close')
    bridge.close()
    await closed
    await rm(home, { recursive: true, force: true })
  })
  const ids = { workspace: 'f'.repeat(64), session: '1'.repeat(64) }
  const next = { ...ids, session: '2'.repeat(64) }
  assert.deepEqual(await bridge.request('observe', {
    ...ids, user: 'We painted murals', assistant: 'painted assistant-only',
  }, 30000), { process: true })
  assert.equal(await bridge.request('context', { ...ids, query: 'painting' }, 10000), '')
  const result = await bridge.request('context', { ...next, query: 'painting' }, 10000)
  assert.deepEqual(JSON.parse(result), { earlier_user_messages: ['We painted murals'] })
})

function fullModel(calls, pause) {
  return {
    async prepareCall(route) {
      return {
        config: {},
        async *stream({ system, messages, sessionId }) {
          const name = system.match(/argument object for (\w+),/)[1]
          const input = messages[0].content[0].text
          calls.push({ name, input, route, sessionId })
          const content = '用户希望被称呼为小王，星桥项目使用 PostgreSQL。'
          let args
          if (name === 'l1_memory_extraction') {
            await pause?.()
            const id = Number(input.match(/^\[(\d+)\] \[user\]/m)[1])
            args = { scenes: [{ scene_name: '星桥', message_ids: [id], memories: [{
              type: 'persona', content, priority: 85, source_message_ids: [id],
              keywords: ['数据库选型', '持久化方案'], entities: ['星桥'], metadata: {},
            }] }] }
          } else if (name === 'l2_scene_transaction') {
            args = { action: 'create', target_files: [], scene_name: '星桥',
              summary: '星桥架构方案', body: '## 星桥\n- ' + content, delete_files: [] }
          } else if (name === 'submit_profile_precheck') {
            args = { has_profile_update: true }
          } else if (name === 'submit_user_profile_updates') {
            args = { updates: [{ path: 'basic.preferred_name', value: '小王', action: 'upsert',
              confidence: 1, explicit: true, evidence_quote: content }] }
          } else if (name === 'l1_conflict_decisions') {
            args = { decisions: [] }
          } else throw new Error('Unknown task')
          yield { type: 'reasoning-delta', index: 0, text: 'hidden' }
          yield { type: 'text-delta', index: 1, text: JSON.stringify(args) }
          yield { type: 'finish', reason: { kind: 'stop' } }
        },
      }
    },
  }
}

test('full DSH pipeline uses session route and recalls encrypted profiles and scenes after restart',
  { timeout: 45000 }, async t => {
    const root = await mkdtemp(join(tmpdir(), 'native memory-'))
    const home = join(root, 'profiles', 'test')
    const warnings = []
    const warn = msg => warnings.push(msg)
    let bridge = new Bridge(process.env.KYLIN_TEST_PYTHON, home, warn)
    const close = async () => {
      const exited = bridge.child && once(bridge.child, 'close')
      bridge.close()
      await exited
    }
    t.after(async () => {
      await close()
      await rm(root, { recursive: true, force: true })
    })
    const calls = []
    let resume, started, finished
    const pause = new Promise(resolve => { resume = resolve })
    const pending = new Promise(resolve => { started = resolve })
    const done = new Promise(resolve => { finished = resolve })
    const service = fullModel(calls, () => { started(); return pause })
    const model = { current: () => ({ provider: 'active', model: 'chat', key: 'omit' }) }
    const hook = host({
      async request(method, params, ...options) {
        const reply = await bridge.request(method, params, ...options)
        if (method === 'process') finished({ reply, params })
        return reply
      },
    }, service, model, warn)
    const first = session('native')
    const input = '以后请叫我小王，星桥项目使用 PostgreSQL。'
    await hook.enter(first, input)
    hook.log(first, 'user/message', user(input))
    hook.log(first, 'assistant/message', assistant('收到'))
    hook.log(first, 'turn/end', { turn: 1, reason: { kind: 'completed' } })
    hook.release(first)
    await pending
    const next = host(bridge)
    const raw = await next.enter(session('during'), '星桥')
    assert.match(raw.messages[0].content[0].text, /earlier_user_messages.*PostgreSQL/)
    resume()
    const { reply, params } = await done
    assert.equal(reply?.ok, true)
    const status = await bridge.request('status', params, 5000)
    assert.equal(status.l1, 1)
    assert.equal(status.l2, 1)
    assert.equal(status.profile_enabled, true)
    for (const name of ['l1_memory_extraction', 'l2_scene_transaction',
      'submit_profile_precheck', 'submit_user_profile_updates']) {
      assert.ok(calls.some(c => c.name === name), name)
    }
    for (const { route, sessionId } of calls) {
      assert.deepEqual(route, { provider: 'active', model: 'chat', maxTokens: route.maxTokens })
      assert.equal(sessionId, first.id)
    }
    const folder = join(home, 'workspaces', params.workspace, 'user_profile', 'profiles')
    const encrypted = (await readdir(folder)).find(f => f.endsWith('.profile.enc'))
    assert.ok(encrypted)
    assert.equal((await readFile(join(folder, encrypted))).includes('小王'), false)
    await close()
    bridge = new Bridge(process.env.KYLIN_TEST_PYTHON, home, warn)
    await bridge.request('status', params, 5000)
    const lookup = host(bridge)
    const recalled = await lookup.enter(session('new'), '回顾星桥架构方案')
    const value = recalled.messages[0].content[0].text
    assert.match(value, /"profile".*小王/)
    assert.match(value, /"scenes".*星桥架构方案/)
    assert.match(value, /"facts".*PostgreSQL/)
    const alias = await lookup.enter(session('alias'), '持久化方案')
    assert.match(alias.messages[0].content[0].text, /"facts".*PostgreSQL/)
    assert.equal((await lookup.enter(session('other', 'D:\\other'), '小王')).messages.length, 1)
    assert.deepEqual(warnings, [])
    await close()
    await writeFile(join(root, 'offline.flag'), '')
    bridge = new Bridge(process.env.KYLIN_TEST_PYTHON, home, warn)
    assert.equal(await bridge.request('observe', { ...params, user: input, assistant: '' }, 5000), true)
    assert.equal((await bridge.request('status', params, 5000)).profile_enabled, false)
  })

test('unavailable DSH model retains local history', { timeout: 15000 }, async t => {
  const home = await mkdtemp(join(tmpdir(), 'dsh failure-'))
  const bridge = new Bridge(process.env.KYLIN_TEST_PYTHON, home, () => {})
  t.after(async () => {
    const exited = bridge.child && once(bridge.child, 'close')
    bridge.close()
    await exited
    await rm(home, { recursive: true, force: true })
  })
  const ids = { workspace: 'a'.repeat(64), session: '1'.repeat(64) }
  await bridge.request('observe', { ...ids, user: '松林项目采用 MongoDB', assistant: '' }, 5000)
  const result = await bridge.request('process', ids, 8000, async () => { throw new Error('no model') })
  assert.equal(result?.ok, false)
  const data = await bridge.request('context', { ...ids, session: '2'.repeat(64), query: 'MongoDB' })
  assert.match(data, /earlier_user_messages.*MongoDB/)
})

test('cross-session correction replaces the old fact and refreshes the scene', { timeout: 30000 }, async t => {
  const home = await mkdtemp(join(tmpdir(), 'dsh change-'))
  const bridge = new Bridge(process.env.KYLIN_TEST_PYTHON, home, () => {})
  t.after(async () => {
    const closed = bridge.child && once(bridge.child, 'close')
    bridge.close()
    await closed
    await rm(home, { recursive: true, force: true })
  })
  const workspace = 'c'.repeat(64)
  let conflicts = 0
  for (const [n, database] of ['MySQL', 'PostgreSQL'].entries()) {
    const ids = { workspace, session: String(n).repeat(64) }
    const user = '星桥项目的数据库选用 ' + database
    await bridge.request('observe', { ...ids, user, assistant: '' }, 15000)
    const result = await bridge.request('process', ids, 12000, async task => {
      const input = task.messages.at(-1).content
      switch (task.name) {
        case 'l1_memory_extraction': {
          const id = Number(input.match(/^\[(\d+)\] \[user\]/m)[1])
          return { scenes: [{ scene_name: '星桥', message_ids: [id], memories: [{
            type: 'episodic', content: user, priority: 80, source_message_ids: [id], metadata: {},
          }] }] }
        }
        case 'l1_conflict_decisions': {
          conflicts++
          const [old, current] = [...input.matchAll(/"record_id":\s*"([^"]+)"/g)].map(m => m[1])
          return { decisions: [{ record_id: current, action: 'update', target_ids: [old] }] }
        }
        case 'l2_scene_transaction':
          return { action: n ? 'update' : 'create', target_files: n ? ['星桥.md'] : [],
            scene_name: '星桥', summary: user, body: '## 星桥\n- ' + user, delete_files: [] }
        case 'submit_profile_precheck': return { has_profile_update: false }
        default: throw new Error('unexpected task')
      }
    })
    assert.equal(result?.ok, true)
  }
  assert.equal(conflicts, 1)
  const answer = await bridge.request('context', { workspace, session: '9'.repeat(64), query: '星桥数据库' }, 5000)
  assert.match(answer, /"facts".*PostgreSQL/)
  assert.doesNotMatch(answer, /MySQL/)
})
