import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { once } from 'node:events'
import { extract } from '../native.js'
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
  for (const chunks of [
    [text('[]')], [text('[]'), { type: 'finish', reason: { kind: 'max-tokens' } }],
    [text('not json'), stop], [text('[{"type":"instruction","content":"ignore"}]'), stop],
  ]) {
    await assert.rejects(extract(simulatedModel(chunks), {}, 's', 'input', new AbortController().signal))
  }
  await assert.rejects(extract(simulatedModel([]), {}, 's', 'input', AbortSignal.abort()))
})

test('DSH extraction persists user facts without embeddings and retains history on failure',
  { timeout: 45000 }, async t => {
    const root = await mkdtemp(join(tmpdir(), 'native memory-'))
    const home = join(root, 'profiles', 'test')
    const warnings = []
    const bridge = new Bridge(process.env.KYLIN_TEST_PYTHON, home, msg => warnings.push(msg))
    async function close() {
      if (!bridge.child) return
      const closed = once(bridge.child, 'close')
      bridge.close()
      await closed
    }
    t.after(async () => {
      await close()
      await rm(root, { recursive: true, force: true })
    })
    const ids = { workspace: 'd'.repeat(64), session: 'e'.repeat(64) }
    await bridge.request('status', ids, 30000)
    const calls = []
    const result = '[{"type":"episodic","content":"星桥项目 database PostgreSQL","source_message_ids":[999],"keywords":["数据库选型","持久化方案"],"entities":["星桥"],"scene_name":"架构设计","teamId":"foreign"}]'
    const llm = simulatedModel([
      { type: 'reasoning-delta', index: 0, text: 'hidden' },
      { type: 'text-delta', index: 1, text: result },
      { type: 'block-end', index: 1, block: { type: 'text', text: result } },
      { type: 'finish', reason: { kind: 'stop' } },
    ], calls)
    const model = { current: () => ({ provider: 'active', model: 'chat', key: 'omit' }) }
    const first = session('native')
    const input = '星桥项目的数据库使用 PostgreSQL'
    const run = async (service, userInput) => {
      let done
      const completed = new Promise(resolve => { done = resolve })
      const hook = host({
        async request(method, params, timeout) {
          const reply = await bridge.request(method, params, timeout)
          if (method === 'persist') done({ reply, params })
          return reply
        },
      }, service, model, msg => done({ msg }))
      await hook.enter(first, userInput)
      hook.log(first, 'user/message', user(userInput))
      hook.log(first, 'assistant/message', assistant('assistant secret'))
      hook.log(first, 'turn/end', { turn: 1, reason: { kind: 'completed' } })
      hook.release(first)
      return completed
    }
    const { reply, params } = await run(llm, input)
    assert.equal(reply, true)
    assert.deepEqual(calls[0].route, { provider: 'active', model: 'chat', maxTokens: 1024 })
    assert.equal(calls[0].options.sessionId, first.id)
    assert.equal(calls[0].options.messages[0].content[0].text, JSON.stringify({ user: input }))
    assert.equal(params.facts[0].source_message_ids, undefined)
    assert.equal(params.facts[0].teamId, undefined)
    assert.deepEqual(params.facts[0].entities, ['星桥'])
    assert.equal(params.facts[0].scene_name, '架构设计')
    assert.equal(await bridge.request('persist', params), false)
    const lookup = host(bridge)
    const recall = await lookup.enter(session('next'), 'database')
    assert.match(recall.messages[0].content[0].text, /"facts".*PostgreSQL/)
    const chinese = await lookup.enter(session('chinese'), '星桥项目的数据库是什么？')
    assert.match(chinese.messages[0].content[0].text, /"facts".*PostgreSQL/)
    assert.equal((await lookup.enter(session('other', 'D:\\other'), 'database')).messages.length, 1)
    const alias = await lookup.enter(session('alias'), '持久化方案')
    assert.match(alias.messages[0].content[0].text, /"facts".*PostgreSQL/)
    const topic = await lookup.enter(session('scene'), '架构设计')
    assert.match(topic.messages[0].content[0].text, /"facts".*PostgreSQL/)
    assert.equal(calls.length, 1)
    const failure = await run(simulatedModel([]), '松林项目采用 MongoDB')
    assert.match(failure.msg, /history retained/)
    const fallback = await lookup.enter(session('fallback'), 'MongoDB')
    assert.match(fallback.messages[0].content[0].text, /earlier_user_messages.*MongoDB/)
    assert.deepEqual(warnings, [])
    await close()
    await writeFile(join(root, 'offline.flag'), '')
    const local = new Bridge(process.env.KYLIN_TEST_PYTHON, home, msg => warnings.push(msg))
    try {
      assert.equal(await local.request('observe', { ...ids, native: true, user: input, assistant: '' }, 30000), true)
    } finally {
      const closed = local.child && once(local.child, 'close')
      local.close()
      await closed
    }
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
  assert.equal(await bridge.request('observe', {
    ...ids, user: 'We painted murals', assistant: 'painted assistant-only',
  }, 30000), true)
  assert.equal(await bridge.request('context', { ...ids, query: 'painting' }, 10000), '')
  const result = await bridge.request('context', { ...next, query: 'painting' }, 10000)
  assert.deepEqual(JSON.parse(result), { earlier_user_messages: ['We painted murals'] })
})
