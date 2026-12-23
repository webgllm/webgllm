import assert from "node:assert/strict"
import test from "node:test"
import { Engine } from "./engine.js"
import type { NativeSpec } from "./gpu/webgpu.js"

test("a batch and a single token can share a 4-bit matrix without sharing incompatible pipelines", () => {
  const split = Reflect.get(Engine.prototype, "splitPartials")
  const programs: NativeSpec[] = []
  const state = {
    gpu: {
      nativeProgram(spec: NativeSpec) {
        programs.push(spec)
        return spec
      },
      run() {}
    },
    config: { hiddenSize: 2048 },
    tuned: { matvec: 0 },
    buffers: { partial: {} },
    bufferSpecs: new Map(),
    storedQuants: () => ({})
  }
  const matrix = { bits: 4, blocks: 64, groups: 17, quants: {}, packed: true }
  for (const rows of [1, 4, 8, 3]) split.call(state, {}, matrix, rows)
  const [single, batch] = programs
  assert.equal(programs[2], batch)
  assert.equal(programs[3], single)
  // Four K lanes per group, two threads per lane for a single token.
  // Seventeen groups exercise the guard on the last workgroup.
  assert.deepEqual(single.groups({ width: 17, height: 1 }), [3, 1])
  assert.deepEqual(batch.groups({ width: 17, height: 4 }), [2, 4])
  assert.match(single.code, /workgroupBarrier/)
  assert.doesNotMatch(batch.code, /workgroupBarrier|var<workgroup>/)
  assert.match(batch.code, /let z = z4;/)
  assert.match(batch.code, /if \(live\) \{\s+textureStore/)
  for (const offset of ["", " + 1", " + 2", " + 3"])
    assert.ok(batch.code.includes(`rd(bW[base + kb * 4${offset}]`))

  split.call(state, {}, { ...matrix, bits: 8 }, 4)
  assert.deepEqual(programs[4].groups({ width: 17, height: 4 }), [3, 4])
  assert.match(programs[4].code, /workgroupBarrier/)
})
