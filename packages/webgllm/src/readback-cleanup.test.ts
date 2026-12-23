// A pending readback's pixel buffer and fence are freed when the guess read
// forward meanwhile (Engine.forwardGuess) throws, not only once it's read.
import assert from "node:assert/strict"
import test from "node:test"
import { Engine } from "./engine.js"
import { Gpu } from "./gpu/gl.js"
import { SubmissionBudget } from "./gpu/submission-budget.js"

function fakeGpu() {
  const live = { buffers: 0, syncs: 0 }
  const gpu = Object.create(Gpu.prototype) as Gpu
  Object.assign(gpu, {
    lost: false,
    submissionBudget: new SubmissionBudget(),
    framebuffer: () => ({}),
    submitGpuWork: () => undefined,
    run: () => undefined,
    program: () => ({}),
    texture: () => ({}),
    gl: {
      PIXEL_PACK_BUFFER: 1,
      FRAMEBUFFER: 2,
      createBuffer: () => (live.buffers++, {}),
      deleteBuffer: () => void live.buffers--,
      fenceSync: () => (live.syncs++, {}),
      deleteSync: () => void live.syncs--,
      bindBuffer() {},
      bindFramebuffer() {},
      bufferData() {},
      readPixels() {},
      flush() {}
    }
  })
  return { gpu, live }
}

function fakeEngine() {
  const { gpu, live } = fakeGpu()
  const engine = Object.create(Engine.prototype) as Engine
  Object.assign(engine, {
    gpu,
    config: { vocabSize: 1024 },
    buffers: { chunkMax: {}, chunkRank: {}, chunkByRank: {}, candidates: {}, ids: {}, mask: {} },
    allowedEnabled: false,
    allowedTokens: null,
    allowedRows: 0,
    allowedStride: 0,
    greedyOut: {},
    head: async () => ({ logits: {}, split: 1, stride: 1 }),
    forwardGuess: async () => {
      throw new Error("The cache is full.")
    }
  })
  return { engine, live }
}

test("greedy readback frees its buffer and fence when the guess throws", async () => {
  const { engine, live } = fakeEngine()
  await assert.rejects(engine.argmax(0, 1, 1, [], true), /cache is full/)
  assert.deepEqual(live, { buffers: 0, syncs: 0 })
})

test("top-k readback frees its buffer and fence when the guess throws", async () => {
  const { engine, live } = fakeEngine()
  await assert.rejects(engine.pick(0, 1, 4, 1, [], true), /cache is full/)
  assert.deepEqual(live, { buffers: 0, syncs: 0 })
})

test("top-k with the unmasked candidates too frees both readbacks when the guess throws", async () => {
  const { engine, live } = fakeEngine()
  Object.assign(engine, { allowedEnabled: true, allowedRows: 1 })
  await assert.rejects(engine.pick(0, 1, 4, 1, [], true, 0, 0, true), /cache is full/)
  assert.deepEqual(live, { buffers: 0, syncs: 0 })
})

test("top-k under a mask picks the unmasked candidates first, then the masked ones, and returns both", async () => {
  const { engine, live } = fakeEngine()
  const allowedFlags: number[] = []
  let reads = 0
  Object.assign(engine.gpu, {
    run: (pass: { uniforms?: { uAllowedEnabled?: { int: number } } }) => {
      if (pass.uniforms?.uAllowedEnabled) allowedFlags.push(pass.uniforms.uAllowedEnabled.int)
    },
    wait: async () => undefined
  })
  const gl = (engine.gpu as unknown as { gl: Record<string, unknown> }).gl
  gl.getBufferSubData = (_target: number, _offset: number, out: Float32Array) => out.fill(++reads)
  Object.assign(engine, { allowedEnabled: true, allowedRows: 1 })
  const [row] = await engine.pick(0, 1, 1, 1, [], false, 0, 0, true)
  // Each selection's passes that read the mask: the chunk maxima and the gather, unmasked then masked.
  assert.deepEqual(allowedFlags, [0, 0, 1, 1])
  assert.equal(row!.unmasked!.logits[0], 1)
  assert.equal(row!.logits[0], 2)
  assert.deepEqual(live, { buffers: 0, syncs: 0 })
  // Without a mask in force there's one selection, and no unmasked candidates.
  Object.assign(engine, { allowedEnabled: false })
  allowedFlags.length = 0
  const [plain] = await engine.pick(0, 1, 1, 1, [], false, 0, 0, true)
  assert.equal(plain!.unmasked, undefined)
  assert.deepEqual(allowedFlags, [0, 0])
})

test("top-k with the unmasked candidates too frees the unmasked readback when the masked selection throws", async () => {
  const { engine, live } = fakeEngine()
  Object.assign(engine.gpu, {
    run: (pass: { uniforms?: { uAllowedEnabled?: { int: number } } }) => {
      if (pass.uniforms?.uAllowedEnabled?.int === 1) throw new Error("The masked selection failed.")
    }
  })
  Object.assign(engine, { allowedEnabled: true, allowedRows: 1 })
  await assert.rejects(engine.pick(0, 1, 1, 1, [], false, 0, 0, true), /masked selection failed/)
  assert.deepEqual(live, { buffers: 0, syncs: 0 })
})

test("top-k with the unmasked candidates too frees the masked readback when the unmasked read rejects", async () => {
  const { engine, live } = fakeEngine()
  let waits = 0
  Object.assign(engine.gpu, {
    wait: async () => {
      if (waits++ === 0) throw new Error("The unmasked read failed.")
    }
  })
  Object.assign(engine, { allowedEnabled: true, allowedRows: 1 })
  await assert.rejects(engine.pick(0, 1, 1, 1, [], false, 0, 0, true), /unmasked read failed/)
  assert.deepEqual(live, { buffers: 0, syncs: 0 })
})

test("one WebGPU row gathers by chunk rank, including both sides of an allowed mask", async () => {
  const { engine } = fakeEngine()
  Object.assign(engine, { pickSpecs: new Map(), allowedEnabled: true, allowedRows: 1 })
  const passes: string[][] = []
  const flags: number[] = []
  Object.assign(engine.gpu, {
    nativeProgram: (spec: unknown) => spec,
    run: ({ program, uniforms, rect }: {
      program: { inputs?: { name: string }[]; groups: (rect: unknown) => number[] }
      uniforms: { uAllowedEnabled: { int: number }; uCount: { int: number } }
      rect: { width: number; height: number }
    }) => {
      const inputs = program.inputs?.map(input => input.name) ?? []
      passes.push(inputs)
      if (inputs.includes("uMax")) {
        flags.push(uniforms.uAllowedEnabled.int)
        assert.equal(uniforms.uCount.int, 2)
        assert.deepEqual([rect.width, rect.height], [66, 2])
        // Four input chunks compete for the two result rows.
        assert.deepEqual(program.groups(rect), [4, 1])
      }
    },
    readStart: () => async () => new Float32Array(2 * 66 * 4),
    readNow: async () => new Float32Array(4 * 66 * 4)
  })
  await engine.pick(0, 1, 2, 1, [], false, 0, 0, true)
  assert.equal(passes.length, 4)
  assert.deepEqual(flags, [0, 1])
  passes.length = 0
  await engine.pick(0, 2, 2, 1, [])
  assert.equal(passes.length, 4)
  assert.deepEqual(flags, [0, 1])
})
