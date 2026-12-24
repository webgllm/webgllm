import assert from "node:assert/strict"
import { mock, test } from "node:test"
import { Engine, TUNING } from "./engine.js"

type Layer = { gateUp: { N: number; K: number }; down: { N: number; K: number } }
type Probe = {
  layers: Layer[]; work: number[] | null; unpaced: number
  layerWork: (index:number)=>number; charge:(work:number)=>Promise<void>
  tune: Engine["tune"]
}
for(const mode of ["success","stopped","throw"] as const)for(const warm of [false,true]){
  test(`subset tuning restores work estimates: ${mode}, ${warm?"populated":"empty"} cache`,async()=>{
    const prior={...TUNING};Object.assign(TUNING,{tuneLayers:8,paceLayers:1,quad:1,f16Matmul:1})
    let clock=0;const timer=mock.method(performance,"now",()=>clock+=100)
    const layers=Array.from({length:24},(_,i)=>({gateUp:{N:i+1,K:10},down:{N:4,K:6}}))
    const saved=warm?layers.map(l=>l.gateUp.N*l.gateUp.K+l.down.N*l.down.K):null
    const probe=Object.create(Engine.prototype) as Probe
    let paced=0,forwarded=0,stopped=false
    Object.assign(probe,{
      layers,work:saved,unpaced:0,batchSize:512,capacity:576,contextLength:8192,
      buffers:{},mrt:{chunks:false},tuneReport:{},tuned:{shortSplit:null,f16Matmul:null,f16Pack:null,flashDecode:null},
      gpu:{finish:async()=>undefined,pace:async()=>{paced++}},
      matmul:()=>undefined,reset:()=>{probe.unpaced=0},f16Mats:()=>[{rgba4:true}],f16Sized:()=>true,usesF16:()=>false,f16Trim:()=>undefined,
      forwardHidden:async()=>{
        forwarded++;assert.equal(probe.layers.length,8)
        probe.layerWork(0);assert.equal(probe.work?.length,8,"subset gets its own estimates")
        if(mode==="throw")throw new Error("interrupted tuning forward")
        if(mode==="stopped")stopped=true
        return 0
      }
    })
    Object.defineProperty(probe,"quadMatmuls",{value:true})
    try{
      if(mode==="throw")await assert.rejects(probe.tune(()=>stopped),/interrupted tuning forward/)
      else {const picked=await probe.tune(()=>stopped);assert.equal(picked===null,mode==="stopped")}
      assert.ok(forwarded>0);assert.equal(probe.layers,layers)
      assert.equal(probe.work,saved,"restore estimates for the original layer list, including an empty cache")
      await probe.charge(0);assert.equal(paced,0,"zero queued work must not pace after tuning")
      assert.ok(Number.isFinite(probe.layerWork(8)));assert.equal(probe.work?.length,24)
    }finally{timer.mock.restore();Object.assign(TUNING,prior)}
  })
}

test("tuning's token forwards stay inside a small context: a stretch holds no more than the cache has room for", async () => {
  for (const contextLength of [1, 3, 8, 64]) {
    const prior = { ...TUNING }
    Object.assign(TUNING, { lanes: 0, bufferPairs: -1, quad: 0 })
    // A fast clock: a forward takes 0.1 ms, so a timed stretch would hold 16 of them.
    let clock = 0
    const timer = mock.method(performance, "now", () => (clock += 0.05))
    const stored = { N: 8, K: 32, bits: 4, stored: {} }
    const layers = Array.from({ length: 2 }, () => ({ gateUp: stored, down: stored }))
    let position = 0, most = 0, forwards = 0, resets = 0
    const probe = Object.create(Engine.prototype) as { tune: Engine["tune"] }
    Object.assign(probe, {
      layers, work: null, unpaced: 0, batchSize: 512, capacity: 576, contextLength,
      buffers: {}, mrt: { chunks: false }, tuneReport: {}, tuned: {},
      gpu: { finish: async () => undefined, pace: async () => undefined, sharesLoops: true, coopThreads: 0 },
      matmul: () => undefined, f16Mats: () => [], f16Sized: () => true, usesF16: () => false, f16Trim: () => undefined, f16Scratch: () => false,
      reset: () => { position = 0; resets++ },
      forwardHidden: async (tokens: ArrayLike<number>) => {
        if (position + tokens.length > contextLength) throw new Error(`The cache holds ${contextLength} tokens; this would need ${position + tokens.length}.`)
        position += tokens.length
        most = Math.max(most, position)
        forwards++
        return 0
      }
    })
    Object.defineProperty(probe, "quadMatmuls", { value: false })
    try {
      const picked = await probe.tune(() => false, { alreadyBusy: true })
      assert.ok(picked, `a context of ${contextLength} tunes`)
      assert.ok(forwards > 4 && resets > 4)
      assert.ok(most <= contextLength, `${most} tokens in a cache of ${contextLength}`)
      // (Where there's room, a stretch still holds several forwards: the reset stays outside it.)
      if (contextLength >= 16) assert.equal(most, 16)
    } finally {
      timer.mock.restore()
      Object.assign(TUNING, prior)
    }
  }
})

test("only a short prompt with a measured win is split, preserving token order and the last row", async () => {
  const batches: number[][] = []
  const engine = Object.assign(Object.create(Engine.prototype), {
    gpu: {}, contextLength: 256, capacity: 64, position: 0, guessAt: null, tuned: { splitPrompt: true },
    forwardBatch: async (tokens: number[]) => {
      batches.push(tokens)
      return tokens.length - 1
    }
  }) as Engine
  const check = async (n: number, expected: number[], options = { prompt: true }) => {
    batches.length = 0
    const tokens = Array.from({ length: n }, (_, i) => i)
    const row = await engine.forwardHidden(tokens, options)
    assert.deepEqual(batches.map(batch => batch.length), expected)
    assert.deepEqual(batches.flat(), tokens)
    assert.equal(row, expected.at(-1)! - 1)
  }
  await check(8, [8])
  await check(9, [8, 1])
  await check(19, [8, 8, 3])
  await check(24, [8, 8, 8])
  await check(25, [25])
  await check(19, [19], { prompt: false })
  engine.tuned.splitPrompt = false
  await check(19, [19])
})

test("short prompt calibration needs a win in both orders and reuses either result", async (t) => {
  let now = 0
  t.mock.method(performance, "now", () => now)
  for (const [cost, win] of [[2, true], [4, false], [5, false]] as const) {
    const calls: number[] = []
    const probe = Object.assign(Object.create(Engine.prototype), {
      contextLength: 24, capacity: 64, config: {}, layers: [{ gateUp: { stored: {} } }], tuned: {},
      gpu: { finish: async () => undefined }, reset() {},
      forwardBatch: async (tokens: number[]) => {
        calls.push(tokens.length)
        now += tokens.length === 8 ? cost : 12
      }
    })
    await probe.measureShortPrompt()
    assert.equal(probe.tuned.splitPrompt, win)
    assert.deepEqual(calls, [24, 8, 8, 8, 24, 8, 8, 8, 8, 8, 8, 24])
    calls.length = 0
    await probe.measureShortPrompt()
    assert.deepEqual(calls, [])
  }
})

test("slow short prompts sample real forwards once in both orders, separately by batch count", async t => {
  let now = 0
  t.mock.method(performance, "now", () => now)
  for (const [cost, win] of [[2, true], [4, false], [5, false]] as const) {
    const batches: number[] = []
    let waits = 0
    const engine = Object.assign(Object.create(Engine.prototype), {
      gpu: { nativeProgram() {}, expectedFrameMs: 16, finish: async () => { waits++ } },
      position: 0, contextLength: 1024, capacity: 64, batchSize: 512, guessAt: null,
      tuned: { splitPrompt: false, submissionMs: 120 }, shortTimings: new Map(),
      forwardBatch: async (tokens: number[]) => {
        batches.push(tokens.length)
        now += tokens.length <= 8 ? cost : 12
        return tokens.length - 1
      }
    }) as Engine
    const run = async (n: number, expected: number[], prompt = true) => {
      batches.length = 0
      const row = await engine.forwardHidden(Array(n).fill(0), { prompt })
      assert.equal(row, expected.at(-1)! - 1)
      assert.deepEqual(batches, expected)
    }
    await run(19, [19])
    await run(19, [19], false)
    await run(15, [15])
    await run(24, [8, 8, 8])
    await run(19, [8, 8, 3])
    await run(17, [17])
    await run(20, win ? [8, 8, 4] : [20])
    await run(16, [8, 8])
    await run(8, [8])
    await run(25, [25])
    assert.equal(waits, 6)
  }
})

test("short prompt timing leaves fast pipelines, WebGL, long contexts and full rows alone", async () => {
  const calls: number[] = []
  const gpu = { nativeProgram() {}, expectedFrameMs: 16, finish: async () => assert.fail("unexpected timing fence") }
  const state = {
    gpu: {} as Partial<typeof gpu>,
    position: 0, contextLength: 1024, capacity: 64, batchSize: 512, guessAt: null,
    tuned: { splitPrompt: false, submissionMs: 120 }, shortTimings: new Map<number, number[]>(),
    forwardBatch: async (tokens: number[]) => {
      calls.push(tokens.length)
      return tokens.length - 1
    }
  }
  const engine = Object.assign(Object.create(Engine.prototype), state) as Engine
  const prompt = Array(19).fill(0)
  await engine.forwardHidden(prompt, { prompt: true })
  Object.assign(engine, { gpu })
  state.tuned.submissionMs = 32
  await engine.forwardHidden(prompt, { prompt: true })
  state.tuned.submissionMs = 120
  await engine.forwardHidden(prompt, { prompt: true, fullRows: true })
  Object.assign(engine, { position: 513 })
  await engine.forwardHidden(prompt, { prompt: true })
  assert.equal(state.shortTimings.size, 0)
  assert.deepEqual(calls, [19, 19, 19, 19])
})

test("native prompt rows are timed once in both orders on the feed-forward down projection", async (t) => {
  let now = 0
  t.mock.method(performance, "now", () => now)
  const probe = (costs: number[]) => {
    const seen: number[] = []
    const engine = Object.assign(Object.create(Engine.prototype), {
      tuned: {}, batchSize: 512, contextLength: 160, capacity: 256,
      layers: [{ down: { bits: 4, stored: {} } }],
      buffers: { act: {}, ffnOut: {} },
      f16: { wbuf: {} }, gpu: { coopThreads: 32768, finish: async () => {} },
      async matmul(input: unknown, matrix: unknown, out: unknown, rows: number) {
        assert.equal(rows, 160)
        assert.equal(input, engine.buffers.act)
        assert.equal(matrix, engine.layers[0].down)
        assert.equal(out, engine.buffers.ffnOut)
        seen.push(engine.tuned.gemmRowGroups)
        now += costs[seen.length - 1]
      }
    })
    return { engine, seen }
  }
  // The first two rounds warm both orders. A split vote repeats only
  // the order in which the challenger failed to clear the margin.
  for (const [costs, retry, expected] of [
    [[100, 90, 95, 100], [], 2],
    [[100, 99, 99, 100], [], 1],
    [[100, 90, 102, 100, 99, 100], [2, 1], 1],
    [[100, 90, 102, 100, 94, 100], [2, 1], 2],
    [[100, 105, 90, 100, 100, 93], [1, 2], 2]
  ] as const) {
    const { engine, seen } = probe([300, 600, 130, 105, ...costs])
    await engine.measurePromptRows()
    assert.equal(engine.tuned.gemmRowGroups, expected)
    await engine.measurePromptRows()
    assert.deepEqual(seen, [1, 2, 2, 1, 1, 2, 2, 1, ...retry])
  }
  for (const skip of [
    { f16: null }, { f16: {} }, { layers: [] }, { contextLength: 8 }, { capacity: 8 },
    { gpu: { coopThreads: 0 } }, { tuned: { gemmRowGroups: 2 } },
    { layers: [{ down: { bits: 8, stored: {} } }] }
  ]) {
    const { engine, seen } = probe([])
    Object.assign(engine, skip)
    await engine.measurePromptRows()
    assert.deepEqual(seen, [])
  }
  const { engine, seen } = probe([])
  const pin = TUNING.gemmRowGroups
  try {
    TUNING.gemmRowGroups = 1
    await engine.measurePromptRows()
    assert.deepEqual(seen, [])
  } finally {
    TUNING.gemmRowGroups = pin
  }
  engine.gpu.finish = async () => { throw new Error("interrupted") }
  await assert.rejects(engine.measurePromptRows(), /interrupted/)
  assert.equal(engine.tuned.gemmRowGroups, undefined)
})

test("a shared prompt matmul uses the current full slice and keeps the clipped tail separate", () => {
  const engine = Object.assign(Object.create(Engine.prototype), {
    gpu: { coopThreads: 32768 }, bufferSpecs: new Map(), tuned: {}
  })
  const fast = engine.promptBufferSpec(64)
  assert.notEqual(fast, engine.promptBufferSpec(128))
  const tail = engine.promptBufferSpec(0)
  engine.tuned.sharedGemmLoop = true
  const shared = engine.promptBufferSpec(64)
  assert.notEqual(shared, fast)
  assert.equal(shared, engine.promptBufferSpec(128))
  assert.match(shared.code, /let trips = u.kqSlice >> 1u;/)
  assert.equal(tail, engine.promptBufferSpec(0))
  assert.match(tail.code, /min\(u.kq, kq0 \+ u.kqSlice\)/)
  engine.tuned.gemmRowGroups = 2
  assert.notEqual(shared, engine.promptBufferSpec(64))
})
