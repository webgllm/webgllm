import assert from "node:assert/strict"
import test from "node:test"
import { Engine } from "./engine.js"
import { attentionError } from "./attention-check.js"

function fake(linear = false) {
  return {
    config: {
      vocabSize: 128,
      headDim: 1,
      numHeads: 1,
      numKvHeads: 1,
      ...(linear && { linear: {} })
    },
    layers: [{ type: "full_attention" }, { type: "full_attention" }],
    contextLength: 8192,
    work: null,
    position: 0,
    forwards: 0,
    chunkErrors: null as number[] | null,
    debug: null,
    kvDebug: null,
    // (No embedding rows sampled: headError checks nothing.)
    embeddingSamples: new Map(),
    finalNormValues: null,
    headError: Reflect.get(Engine.prototype, "headError") as () => Promise<number>,
    reset() {
      this.position = 0
    },
    async forward(tokens: number[]) {
      this.forwards++
      this.position += tokens.length
      this.chunkErrors?.push(0.1)
      return new Float32Array(1)
    },
    async recurrenceError() {
      return 0.7
    },
    async panelError(_tokens: number[], reuse: boolean) {
      if (!linear) {
        assert.equal(reuse, true)
        assert.equal(this.position, 40)
      }
      this.position = 0
      return 0.2
    },
    gpu: {
      delete() {
        return undefined
      }
    }
  }
}
test("startup checks reuse real reference inputs and leave no model cache", async () => {
  const state = fake()
  const error = await Engine.prototype.selfCheck.call(
    state as unknown as Engine
  )
  assert.equal(error, 0.2)
  assert.equal(state.forwards, 1)
  assert.equal(state.position, 0)
  assert.equal(state.chunkErrors, null)
})
test("recurrent models retain their existing numerical rejection result", async () => {
  const state = fake(true)
  assert.equal(
    await Engine.prototype.selfCheck.call(state as unknown as Engine),
    0.7
  )
})
test("a failed reference forward always clears its cache even when reuse was requested", async () => {
  const state = fake()
  state.forward = async () => {
    state.position = 40
    throw new Error("GPU read failed")
  }
  await assert.rejects(
    attentionError(state as unknown as Engine, [1, 2, 3], true),
    /GPU read failed/
  )
  assert.equal(state.position, 0)
})

test("the fused startup check conservatively converts GPU-relative error to a CPU-relative bound", async () => {
  const state = fake()
  state.panelError = async () => 0
  const error = await Engine.prototype.selfCheck.call(
    state as unknown as Engine
  )
  assert.ok(Math.abs(error - 0.1 / 0.9) < 1e-12)
  assert.equal(state.position, 0)
})

test("dense startup checks retain every attention layout and restore layer indexing on failure", async () => {
  const state = fake()
  const layers = [
    { type: "full_attention" },
    { type: "full_attention" },
    { type: "sliding_attention" },
    { type: "sliding_attention", attention: { ring: true } },
    { type: "full_attention" }
  ]
  Object.assign(state, { layers })
  const config = state.config
  state.forward = async () => {
    assert.equal(state.layers.length, 4)
    assert.deepEqual(Reflect.get(state.config, "layerTypes"), [
      "full_attention",
      "sliding_attention",
      "sliding_attention",
      "full_attention"
    ])
    throw new Error("reference read failed")
  }
  await assert.rejects(
    Engine.prototype.selfCheck.call(state as unknown as Engine),
    /reference read failed/
  )
  assert.equal(state.layers, layers)
  assert.equal(state.config, config)
  assert.equal(state.position, 0)
})

/**
 * selfCheck's state with the real panelError, whose forwards fail past
 * `contextLength` as the engine's do.
 */
function bounded(contextLength: number, linear = false) {
  const state = fake(linear)
  const panelError = Reflect.get(Engine.prototype, "panelError") as (...args: unknown[]) => Promise<number>
  const forward = async (tokens: number[]) => {
    assert.ok(tokens.length > 0, "a forward reads at least a token")
    if (state.position + tokens.length > contextLength)
      throw new Error(`The cache holds ${contextLength} tokens; this would need ${state.position + tokens.length}.`)
    state.position += tokens.length
    state.chunkErrors?.push(0.1)
    Reflect.get(state, "panelErrors")?.push(0.2)
    return new Float32Array(1)
  }
  return Object.assign(state, {
    contextLength,
    mrt: { chunks: true },
    tuned: { flashDecode: null },
    panelErrors: null,
    forward,
    forwardHidden: forward,
    panelError,
    gpu: { ...state.gpu, finish: async () => undefined }
  })
}

for (const linear of [false, true]) {
  test(`startup checks fit a small requested context${linear ? " (recurrent model)" : ""}`, async () => {
    for (const contextLength of [3, 8, 40, 41, 64]) {
      const state = bounded(contextLength, linear)
      const error = await Engine.prototype.selfCheck.call(state as unknown as Engine)
      assert.ok(Number.isFinite(error), `context ${contextLength}`)
      assert.equal(state.position, 0)
    }
  })
}

test("the warm-up fits a small requested context", async () => {
  for (const contextLength of [3, 9, 13, 64, 65, 8192]) {
    let position = 0
    const sizes: number[] = []
    const state = {
      contextLength,
      get position() { return position },
      capacity: 576,
      batchSize: 128,
      canDraft: true,
      quadMatmuls: false,
      layers: [{ type: "full_attention", attention: {} }],
      work: null,
      warmCounts: {},
      gpu: { compiled: { count: 0 } },
      warmUpLayers: Reflect.get(Engine.prototype, "warmUpLayers"),
      f16Trim() {},
      reset() { position = 0 },
      async forwardHidden(tokens: number[]) {
        assert.ok(tokens.length > 0, "a forward reads at least a token")
        if (position + tokens.length > contextLength)
          throw new Error(`The cache holds ${contextLength} tokens; this would need ${position + tokens.length}.`)
        position += tokens.length
        sizes.push(tokens.length)
        return tokens.length - 1
      },
      async candidates() { return { ids: new Int32Array(1), logits: new Float32Array(1) } },
      async logits() { return new Float32Array(1) },
      async argmax() { return new Int32Array(1) },
      dropGuess() {},
      accept(kept: number) { position -= 2 - kept },
      snapshot() {}
    }
    await Engine.prototype.warmUp.call(state as unknown as Engine)
    assert.equal(position, 0)
    // A big enough context reads every batch shape the warm-up has (a full prompt batch among them).
    if (contextLength === 8192) assert.deepEqual(sizes, [9, 128, 2, 1, 12, 1])
  }
})

test("a context too small for the startup checks fails before the GPU is touched", () => {
  for (const contextLength of [0, 2, 64.5])
    assert.throws(() => new Engine({} as OffscreenCanvas, { contextLength }), /at least 3/)
})

/**
 * forwardBatch on one attention layer with a GPU that only tracks what each
 * texture holds: `project` writes a split matmul's partials for a few rows,
 * else the pair tensor.
 */
function attentionHarness() {
  type Tex = { id: number; width: number; height: number; holds?: string }
  let ids = 0
  const tex = (): Tex => ({ id: ++ids, width: 64, height: 64 })
  const buffers = new Proxy({} as Record<string, unknown>, {
    get(t, k: string) {
      if (k === "residual" || k === "residualSmall" || k === "residualLarge")
        return (t[k] ??= [tex(), tex()])
      if (k === "lin") return undefined
      return (t[k] ??= tex())
    },
    set(t, k: string, v) { t[k] = v; return true }
  })
  const matrix = (name: string) => ({ name, N: 4, K: 4, bits: 8 })
  const layer = {
    type: "full_attention",
    attention: { qkvg: matrix("qkvg"), o: matrix("o"), kv: tex(), qNorm: tex(), kNorm: tex() },
    gateUp: matrix("gateUp"),
    down: matrix("down"),
    operatorNorm: tex(), postOperatorNorm: tex(), ffnNorm: tex(), postFfnNorm: tex()
  }
  const gpu = new Proxy({
    run(o: { inputs?: Record<string, Tex>; output: Tex | Tex[] }) {
      // A copy (the probe's read) carries its input's contents.
      const out = Array.isArray(o.output) ? o.output : [o.output]
      for (const t of out) t.holds = o.inputs?.uX ? o.inputs.uX.holds : "other"
    },
    async read(t: Tex) { return Object.assign(new Float32Array(1), { holds: t.holds }) },
    program: (s: string) => s,
    texture: tex,
    decodeLayers: 0,
    readsPerSlice: 0
  } as Record<string, unknown>, {
    get: (t, k: string) => (k in t ? t[k] : () => undefined)
  })
  const state: Record<string, unknown> = {
    config: { vocabSize: 128, hiddenSize: 4, intermediateSize: 4, headDim: 4, numHeads: 1, numKvHeads: 1,
      layerTypes: ["full_attention"], ropeDimsFull: 4, ropeDimsSliding: 4, normEps: 1e-6 },
    layers: [layer],
    buffers,
    gpu,
    position: 0,
    capacity: 64,
    contextLength: 64,
    kvShift: 10,
    embedding: { bits: 8, quants: tex(), scales: tex(), blocks: 1, rowsPerColumn: 1, rowTexels: 1 },
    mrt: {},
    tuned: {},
    slicing: new Map(),
    quads: new Map(),
    debug: null,
    kvDebug: null,
    prefixSaving: null,
    images: [],
    async reserve() {},
    async charge() {},
    normInput: () => buffers.normed,
    f32: tex,
    f16Trim() {},
    async attention() {},
    addNormed() {},
    splitPartials() { (buffers.partial as Tex).holds = "gateUp"; return 2 },
    async project(_a: Tex, w: { name: string }, out: Tex, n: number) {
      if (n <= 8) { (buffers.partial as Tex).holds = w.name; return 2 }
      out.holds = w.name
      return 0
    },
    async matmul(_a: Tex, w: { name: string }, out: Tex) { out.holds = w.name },
    floatInput: () => undefined,
    layerWork: () => 0
  }
  const engine = new Proxy(state, {
    get(t, k: string) {
      if (k in t) return t[k]
      const real = Reflect.get(Engine.prototype, k)
      return typeof real === "function" ? real : undefined
    }
  })
  return { engine, gpu, layer }
}

async function probedQkvg(rows: number) {
  const { engine } = attentionHarness()
  let seen: string | undefined
  const forwardBatch = Reflect.get(Engine.prototype, "forwardBatch") as (...a: unknown[]) => Promise<number>
  await forwardBatch.call(engine, Array(rows).fill(1), async (_l: number, name: string, read: () => Promise<{ data: { holds?: string } }>) => {
    if (name === "qkvg") seen = (await read()).data.holds
  })
  return seen
}

test("the attention probe reads the q|k|v|gate projection the GPU computed, split or not", async () => {
  // (A short probe, for a small context, takes the split matmul.)
  for (const rows of [1, 8, 9, 40]) assert.equal(await probedQkvg(rows), "qkvg", `${rows} rows`)
})

test("a WebGPU guess submits at the paced boundaries and once at the end", async () => {
  const run = async (webgpu: boolean, guess: boolean, layers = 2, reads = 1024) => {
    const { engine, gpu, layer } = attentionHarness()
    const calls: string[] = []
    engine.layers = Array(5).fill(layer)
    Object.assign(gpu, {
      ...(webgpu && { nativeProgram: () => ({}) }),
      groupsDecode: false, decodeLayers: layers, readsPerSlice: reads,
      pace: async () => { calls.push("pace") },
      flush: () => { calls.push("flush") }
    })
    if (guess) await Reflect.get(Engine.prototype, "forwardGuess").call(engine)
    else await Reflect.get(Engine.prototype, "forwardBatch").call(engine, [1, 2])
    return calls
  }
  assert.deepEqual(await run(true, true), ["pace", "pace", "flush"])
  assert.deepEqual(await run(true, true, 8), ["flush"])
  assert.deepEqual(await run(true, true, 0), Array(5).fill("flush"))
  assert.deepEqual(await run(true, true, 2, 0), Array(5).fill("flush"))
  const perLayer = ["flush", "pace", "flush", "flush", "pace", "flush"]
  assert.deepEqual(await run(false, true), [...perLayer, "flush"])
  assert.deepEqual(await run(true, false), perLayer)
})

test("a partial guess embeds once and finishes only the remaining layers on a hit", async () => {
  const { engine, gpu, layer } = attentionHarness()
  const calls: number[] = []
  let embeds = 0
  engine.layers = Array.from({ length: 5 }, (_, i) => ({
    ...layer, down: { ...layer.down, name: i }
  }))
  const project = engine.project as (...args: unknown[]) => Promise<number>
  engine.project = (a: unknown, w: { name: number }, ...rest: unknown[]) => {
    if (typeof w.name === "number") calls.push(w.name)
    return project(a, w, ...rest)
  }
  const run = gpu.run as (o: unknown) => void
  gpu.nativeProgram = () => ({})
  gpu.run = (o: { inputs?: { uIds?: unknown } }) => {
    if (o.inputs?.uIds) embeds++
    run(o)
  }
  await Reflect.get(Engine.prototype, "forwardGuess").call(engine, 0.4)
  assert.deepEqual(calls, [0, 1])
  assert.equal(engine.position, 0)
  assert.throws(() => Engine.prototype.snapshot.call(engine as unknown as Engine), /pending/)
  await Engine.prototype.keepGuess.call(engine as unknown as Engine)
  assert.deepEqual(calls, [0, 1, 2, 3, 4])
  assert.equal(embeds, 1)
  assert.equal(engine.position, 1)
  assert.equal(engine.guessAt, null)
  Engine.prototype.dropGuess.call(engine as unknown as Engine)
  assert.equal(engine.position, 1)
})

test("a rejected partial guess reverses only the layers already advanced", async () => {
  const { engine, gpu, layer } = attentionHarness()
  gpu.nativeProgram = () => ({})
  const layers = Array.from({ length: 5 }, () => ({ ...layer, conv: { state: [0, 1] } }))
  engine.layers = layers
  engine.position = 9
  engine.convolve = async (conv: { state: number[] }) => { conv.state.reverse(); return 0 }
  await Reflect.get(Engine.prototype, "forwardGuess").call(engine, 0.4)
  assert.deepEqual(layers.map(l => l.conv.state[0]), [1, 1, 0, 0, 0])
  Engine.prototype.dropGuess.call(engine as unknown as Engine)
  assert.deepEqual(layers.map(l => l.conv.state[0]), [0, 0, 0, 0, 0])
  assert.equal(engine.position, 9)
  assert.equal(engine.guessAt, null)
})
