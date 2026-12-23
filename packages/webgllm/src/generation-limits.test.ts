import assert from "node:assert/strict"
import { test } from "node:test"
import { decodePacer, outputTokenLimit } from "./generation-limits.js"

test("omitted output limits use remaining model context, including beyond 4096", () => {
  assert.equal(outputTokenLimit(12_000), 12_000)
  assert.equal(outputTokenLimit(123), 123)
})
test("explicit output limits take precedence while respecting the context boundary", () => {
  assert.equal(outputTokenLimit(12_000, 64), 64)
  assert.equal(outputTokenLimit(12_000, 6000), 6000)
  assert.equal(outputTokenLimit(123, 6000), 123)
  assert.equal(outputTokenLimit(123, 0), 0)
})
test("invalid explicit output limits fail instead of being ignored", () => {
  for (const value of [-1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1])
    assert.throws(() => outputTokenLimit(12_000, value), /nonnegative safe integer/)
})

test("decode pacing counts whole batches, loses credit for stalls and wakes on stop", async (t) => {
  let now = 0
  t.mock.method(performance, "now", () => now)
  t.mock.timers.enable({ apis: ["setTimeout"] })
  const controller = new AbortController()
  const pace = decodePacer(20, controller.signal)
  assert.equal(pace(1), undefined)
  now = 30
  let ready = false
  const batch = pace(4)!.then(() => { ready = true })
  t.mock.timers.tick(119)
  await Promise.resolve()
  assert.equal(ready, false)
  t.mock.timers.tick(1)
  await batch
  now = 500
  assert.equal(pace(5), undefined)
  now = 505
  const pending = pace(6)
  assert.ok(pending)
  controller.abort()
  await pending
  assert.equal(pace(7), undefined)
})
