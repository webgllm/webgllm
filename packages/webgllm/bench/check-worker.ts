/**
 * Correctness check, in a worker: runs the engine over the reference
 * prompt and compares every layer's output and the logits with llama.cpp's
 * (served from /ref/, see bench/README.md).
 */
import { Engine, TUNING } from "../src/engine.js"
import * as K from "../src/gpu/kernels.js"
import type { LayerProbe } from "../src/engine.js"
import type { Texture } from "../src/gpu/gl.js"
import type { WeightPiece } from "../src/weights.js"
import { httpSource } from "../src/byte-source.js"
import { headPermutation, loadGguf } from "../src/load-gguf.js"
import { loadOnnx } from "../src/load-onnx.js"
import { loadTokenizer } from "../src/tokenizer.js"
import { lookupDraft } from "../src/draft.js"

type Manifest = {
  files: Array<{ file: string; name?: string; shape: Array<number> }>
}

const log = (text: string) => postMessage({ type: "log", text })

/** Where the ONNX build's files are served: /onnx-community/ (ONNX_COMMUNITY_DIR) or /onnx/ (ONNX_DIR). */
let onnxDir = "/onnx-community"

/** Where the reference tensors are: /ref/ (llama.cpp, GGUF) or /ref-onnx/ (onnxruntime). */
let refBase = "/ref/"

/** The model's weights: the GGUF from /models/, or the ONNX build from /onnx-community/. */
async function modelPieces(params: {
  model: string
  format?: "gguf" | "onnx"
  /** The ONNX graph's path in its directory (default onnx/model_q4f16.onnx). */
  graph?: string
}) {
  if (params.format !== "onnx")
    return loadGguf(await httpSource(`/models/${params.model}`))
  const config = (await (
    await fetch(`${onnxDir}/config.json`)
  ).json()) as Record<string, unknown>
  return loadOnnx({
    config,
    graph: await httpSource(`${onnxDir}/${params.graph ?? "onnx/model_q4f16.onnx"}`),
    data: await httpSource(
      `${onnxDir}/${params.graph ?? "onnx/model_q4f16.onnx"}_data`
    )
  })
}

/** Rows [from, from + rows) of a float32 [n][dims] reference file. */
async function refRows(file: string, dims: number, from: number, rows: number) {
  const res = await fetch(`${refBase}${file}`, {
    headers: {
      Range: `bytes=${from * dims * 4}-${(from + rows) * dims * 4 - 1}`
    }
  })
  if (!res.ok) throw new Error(`/ref/${file}: ${res.status}`)
  return new Float32Array(await res.arrayBuffer())
}

/** How far `got` is from `want`: relative RMS error, max abs difference, cosine. */
function compare(got: Float32Array, want: Float32Array) {
  let dd = 0
  let ww = 0
  let gw = 0
  let gg = 0
  let max = 0
  let worst = 0
  for (let i = 0; i < want.length; i++) {
    const d = got[i] - want[i]
    dd += d * d
    ww += want[i] * want[i]
    gg += got[i] * got[i]
    gw += got[i] * want[i]
    if (Math.abs(d) > max || Number.isNaN(d)) {
      max = Math.abs(d)
      worst = i
    }
  }
  return {
    rel: Math.sqrt(dd / ww),
    max,
    worst,
    cos: gw / Math.sqrt(gg * ww)
  }
}

const fmt = (r: ReturnType<typeof compare>) =>
  `rel ${r.rel.toExponential(2)}  cos ${r.cos.toFixed(6)}  max ${r.max.toExponential(2)} @${r.worst}`

function softmax(logits: Float32Array) {
  let mx = -Infinity
  for (const v of logits) mx = Math.max(mx, v)
  let sum = 0
  const p = new Float64Array(logits.length)
  for (let i = 0; i < logits.length; i++) {
    p[i] = Math.exp(logits[i] - mx)
    sum += p[i]
  }
  for (let i = 0; i < p.length; i++) p[i] /= sum
  return p
}

function argmax(a: ArrayLike<number>) {
  let best = 0
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i
  return best
}

/** Logit comparison: KL(ref || ours), top-1 agreement, top-5 overlap. */
function compareLogits(got: Float32Array, want: Float32Array) {
  const p = softmax(want)
  const q = softmax(got)
  let kl = 0
  for (let i = 0; i < p.length; i++)
    if (p[i] > 0) kl += p[i] * Math.log(p[i] / Math.max(q[i], 1e-30))
  const top = (a: ArrayLike<number>) =>
    Array.from(a, (v, i) => [v, i] as const)
      .sort((x, y) => y[0] - x[0])
      .slice(0, 5)
      .map(([, i]) => i)
  const tw = top(want)
  const tg = top(got)
  return {
    kl,
    top1: tw[0] === tg[0],
    top5: tg.filter((i) => tw.includes(i)).length,
    ...compare(got, want)
  }
}

async function run(params: {
  model: string
  format?: "gguf" | "onnx"
  ring?: boolean
  batch: number
  precision: "highp" | "mediump"
  layers: boolean
  onnx?: string
  graph?: string
}) {
  if (params.onnx) onnxDir = `/${params.onnx}`
  refBase = params.format === "onnx" ? "/ref-onnx/" : "/ref/"
  const manifest = (await (
    await fetch(`${refBase}manifest.json`)
  ).json()) as Manifest
  const tokensFile = (await (await fetch(`${refBase}tokens.json`)).json()) as {
    token_ids?: Array<number>
    tokens?: Array<number>
    greedy_continuation?: Array<number> | { token_ids?: Array<number> }
  }
  const tokens = tokensFile.token_ids ?? tokensFile.tokens ?? []
  const files = new Set(manifest.files.map((f) => f.file))
  log(`${tokens.length} reference tokens, ${files.size} reference files`)

  const canvas = new OffscreenCanvas(1, 1)
  // The reference check reads every row's logits: prompt batches keep
  // every row's final hidden state (see TUNING.lastRowOnly).
  TUNING.lastRowOnly = 0
  const engine = new Engine(canvas, {
    batchSize: params.batch,
    matmulPrecision: params.precision,
    ringCache: (params as { ring?: boolean }).ring !== false,
    kvBlockRows: (params as { kvRows?: number }).kvRows,
    noMrt: (params as { noMrt?: Array<"scaled" | "quad" | "conv" | "chunks"> }).noMrt
  })
  log(
    `GPU: ${engine.gpu.limits.renderer}, max texture ${engine.gpu.limits.maxTextureSize}`
  )
  const t0 = performance.now()
  // Which layers' q/k rows the loader reordered from the source's head
  // layout: those are the layers whose reference rows need the same order
  // (llama.cpp's full-attention layers; an ONNX graph's only where it has HF's layout).
  const reorderedHeads = new Set<number>()
  async function* noting(pieces: AsyncIterable<WeightPiece>) {
    for await (const piece of pieces) {
      if (piece.kind === "layer" && piece.headsReordered) reorderedHeads.add(piece.layer)
      yield piece
    }
  }
  await engine.load(noting(await modelPieces(params)))
  {
    const c = engine.layoutChoice
    if (c)
      log(
        `LAYOUT ${c.layout} (writing matmul: RGBA4 ${c.rgba4Ms.toFixed(3)} ms, bytes ${c.bytesMs.toFixed(3)} ms)`
      )
  }
  log(
    `loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s, ${(engine.gpu.bytes / 2 ** 20).toFixed(0)} MiB of textures`
  )
  // The per-batch buffers, largest first.
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const buffers = (engine as any).buffers as Record<string, unknown>
  // Shared textures are counted once, under all their names.
  const byId = new Map<number, { names: Array<string>; bytes: number }>()
  for (const [name, value] of Object.entries(buffers)) {
    if (!value) continue
    for (const t of (Array.isArray(value) ? value : [value]) as Array<{
      id: number
      bytes: number
    }>) {
      const entry = byId.get(t.id) ?? { names: [], bytes: t.bytes }
      if (!entry.names.includes(name)) entry.names.push(name)
      byId.set(t.id, entry)
    }
  }
  const merged = new Map<string, number>()
  for (const { names, bytes } of byId.values()) {
    const key = names.join("/")
    merged.set(key, (merged.get(key) ?? 0) + bytes)
  }
  const sizes = [...merged.entries()]
  sizes.sort((x, y) => y[1] - x[1])
  log(
    `buffers: ${sizes.map(([n, b]) => `${n} ${(b / 2 ** 20).toFixed(1)}`).join(", ")} MiB; total ${(sizes.reduce((s2, [, b]) => s2 + b, 0) / 2 ** 20).toFixed(0)} MiB`
  )

  const D = engine.config.hiddenSize
  const V = engine.config.vocabSize
  const worstByLayer = new Map<string, number>()
  const c = engine.config
  const qDims = c.numHeads * c.headDim
  const kvDims = c.numKvHeads * c.headDim
  // The reorder a layer's loader applied, by its rotated dims.
  const perms = (layer: number) => {
    if (!reorderedHeads.has(layer)) return { q: null, k: null }
    const dims = c.layerTypes[layer] === "full_attention" ? c.ropeDimsFull : c.ropeDimsSliding
    return { q: headPermutation(c.numHeads, c.headDim, dims), k: headPermutation(c.numKvHeads, c.headDim, dims) }
  }
  /** Reference rows put in our layout: q/k dims reordered in the layers the loader reordered. */
  const reorder = (
    want: Float32Array,
    dims: number,
    perm: Int32Array | null
  ) => {
    if (!perm) return want
    const out = new Float32Array(want.length)
    for (let r = 0; r < want.length / dims; r++) {
      for (let i = 0; i < dims; i++)
        out[r * dims + i] = want[r * dims + perm[i]]
    }
    return out
  }
  const check = async (
    key: string,
    got: Float32Array,
    file: string,
    dims: number,
    offset: number,
    rows: number,
    perm: Int32Array | null = null,
    scale = 1
  ) => {
    if (!files.has(file)) return
    const want = reorder(await refRows(file, dims, offset, rows), dims, perm)
    const g = scale === 1 ? got : got.map((v) => v * scale)
    const r = compare(g, want)
    worstByLayer.set(key, Math.max(worstByLayer.get(key) ?? 0, r.rel))
    log(`  ${key.padEnd(20)} tokens ${offset}..${offset + rows - 1}  ${fmt(r)}`)
  }
  /** Columns [from, from + width) of a rows × dims tensor. */
  const columns = (
    data: Float32Array,
    rows: number,
    dims: number,
    from: number,
    width: number
  ) => {
    const out = new Float32Array(rows * width)
    for (let r = 0; r < rows; r++)
      out.set(
        data.subarray(r * dims + from, r * dims + from + width),
        r * width
      )
    return out
  }
  // Our probe names → the reference's files.
  const probe: LayerProbe | undefined = params.layers
    ? async (layer, name, read) => {
        const type = c.layerTypes[layer]
        const { q: qPerm, k: kPerm } = perms(layer)
        // Qwen3.5's references are llama.cpp's own tensor names.
        const simple: Record<string, string> = c.linear
          ? {
              op_out: type === "linear_attention" ? "linear_attn_out" : "attn_output",
              lin_o: "attn_output",
              after_op: "attn_residual",
              l_out: "l_out"
            }
          : {
              operator_norm: "operator_norm",
              in_proj: "conv_in_proj",
              conv: "conv_gated",
              op_out: type === "conv" ? "conv_out_proj" : "attn_out_proj",
              after_op: "resid_mid",
              ffn_out: "ffn_out",
              l_out: "l_out",
              attn_out: "attn_gated"
            }
        const wanted = [...Object.keys(simple), "qkvg", "q"].includes(name)
        if (!wanted) return
        const file = (n: string) => `${n}-${layer}.bin`
        const any =
          name === "qkvg"
            ? files.has(file("q_proj"))
            : name === "q"
              ? files.has(file("q_rope"))
              : files.has(file(simple[name]))
        if (!any) return
        const t = await read()
        const rows = t.rows
        const data = t.data.subarray(0, rows * t.dims)
        if (name === "qkvg") {
          await check(
            `q_proj-${layer}`,
            columns(data, rows, t.dims, 0, qDims),
            file("q_proj"),
            qDims,
            t.offset,
            rows,
            qPerm
          )
          await check(
            `k_proj-${layer}`,
            columns(data, rows, t.dims, qDims, kvDims),
            file("k_proj"),
            kvDims,
            t.offset,
            rows,
            kPerm
          )
          await check(
            `v_proj-${layer}`,
            columns(data, rows, t.dims, qDims + kvDims, kvDims),
            file("v_proj"),
            kvDims,
            t.offset,
            rows
          )
          // The reference's gate is after its sigmoid.
          const gate = columns(
            data,
            rows,
            t.dims,
            qDims + 2 * kvDims,
            c.numHeads
          ).map((v) => 1 / (1 + Math.exp(-v)))
          await check(
            `attn_gate-${layer}`,
            gate,
            file("attn_gate"),
            c.numHeads,
            t.offset,
            rows
          )
        } else if (name === "q") {
          await check(
            `q_rope-${layer}`,
            data,
            file("q_rope"),
            qDims,
            t.offset,
            rows,
            qPerm,
            Math.sqrt(c.headDim)
          )
        } else {
          await check(
            `${simple[name]}-${layer}`,
            data,
            file(simple[name]),
            t.dims,
            t.offset,
            rows
          )
        }
      }
    : undefined

  // The prompt in batches, with logits checked at a few rows of each batch.
  engine.reset()
  let agree = 0
  let checked = 0
  let klSum = 0
  const forwardStart = performance.now()
  // Every position scored too, against the fp32 reference where there is
  // one and the main reference.
  const hasFp32 = files.has("logits_fp32.bin")
  const all = { fp32: { kl: 0, top1: 0 }, main: { kl: 0, top1: 0 } }
  const checkedFp32 = { kl: 0, top1: 0, n: 0 }
  for (let start = 0; start < tokens.length; start += params.batch) {
    const batch = tokens.slice(start, start + params.batch)
    await engine.forward(batch, probe)
    engine.snapshot()
    const mid = [0, Math.floor(batch.length / 2), batch.length - 1]
    for (let row = 0; row < batch.length; row++) {
      const got = await engine.logits(row)
      const main = compareLogits(got, await refRows("logits.bin", V, start + row, 1))
      all.main.kl += main.kl
      if (main.top1) all.main.top1++
      if (!hasFp32) continue
      const f = compareLogits(got, await refRows("logits_fp32.bin", V, start + row, 1))
      all.fp32.kl += f.kl
      if (f.top1) all.fp32.top1++
      if (mid.includes(row)) {
        checkedFp32.kl += f.kl
        if (f.top1) checkedFp32.top1++
        checkedFp32.n++
      }
    }
    for (const row of [0, Math.floor(batch.length / 2), batch.length - 1]) {
      const got = await engine.logits(row)
      const want = await refRows("logits.bin", V, start + row, 1)
      const r = compareLogits(got, want)
      checked++
      if (r.top1) agree++
      klSum += r.kl
      log(
        `logits @${start + row}: KL ${r.kl.toExponential(2)}  top1 ${r.top1 ? "same" : "DIFFERENT"}  top5 ${r.top5}/5  ${fmt(r)}`
      )
    }
  }
  log(
    `forward ${((performance.now() - forwardStart) / 1000).toFixed(2)} s (with checks), ${engine.gpu.draws} draws`
  )

  // Writing: the reference's greedy continuation fed one token at a time,
  // each step's logits against llama.cpp's single-token decodes.
  const cont = tokensFile.greedy_continuation
  const continuation = Array.isArray(cont) ? cont : (cont?.token_ids ?? [])
  if (files.has("gen_logits.bin") && continuation.length) {
    let genAgree = 0
    let genKl = 0
    let ours = argmax(
      await engine.logits(
        tokens.length -
          1 -
          Math.floor((tokens.length - 1) / params.batch) * params.batch
      )
    )
    let sameAsRef = ours === continuation[0]
    // gen_logits row i: after feeding continuation token i. Each step also
    // checks the GPU's candidate pick (top 50 chunks, a 1.1 penalty on the
    // tokens so far) against the same pick from the full logits.
    let pickAgree = 0
    let genFp32Kl = 0
    let genFp32Top1 = 0
    const seen = new Set<number>(tokens)
    engine.setSeen(tokens, V)
    for (let i = 0; i < continuation.length; i++) {
      const got = await engine.forward([continuation[i]])
      seen.add(continuation[i])
      engine.markSeen(continuation[i])
      const picked = await engine.candidates(0, 50, 1.1)
      const penalized = got.slice()
      for (const t of seen)
        penalized[t] =
          penalized[t] < 0 ? penalized[t] * 1.1 : penalized[t] / 1.1
      const order = Array.from(penalized, (v, j) => [v, j] as const)
        .sort((a, b) => b[0] - a[0])
        .slice(0, 50)
      const pickedSet = new Map(
        Array.from(picked.ids, (id, j) => [id, picked.logits[j]] as const)
      )
      const exact = order.every(
        ([v, j]) =>
          pickedSet.has(j) &&
          Math.abs((pickedSet.get(j) ?? 0) - v) <
            1e-4 * Math.max(1, Math.abs(v))
      )
      if (exact) pickAgree++
      else log(`candidate pick differs at step ${i}`)
      const want = await refRows("gen_logits.bin", V, i, 1)
      const r = compareLogits(got, want)
      if (files.has("gen_logits_fp32.bin")) {
        const f = compareLogits(got, await refRows("gen_logits_fp32.bin", V, i, 1))
        genFp32Kl += f.kl
        if (f.top1) genFp32Top1++
      }
      if (r.top1) genAgree++
      genKl += r.kl
      ours = argmax(got)
      if (i + 1 < continuation.length && ours !== continuation[i + 1])
        sameAsRef = false
      if (i < 4 || !r.top1)
        log(
          `decode step ${i + 1}: KL ${r.kl.toExponential(2)}  top1 ${r.top1 ? "same" : "DIFFERENT"}  top5 ${r.top5}/5  ${fmt(r)}`
        )
    }
    const steps = continuation.length
    log(
      `DECODE SUMMARY: top-1 agreement ${genAgree}/${steps}, mean KL ${(genKl / steps).toExponential(2)}, greedy path ${sameAsRef ? "identical" : "diverges"} over ${continuation.length} tokens`
    )
    log(
      `CANDIDATES: GPU top-50 pick with penalty matches the full logits at ${pickAgree}/${steps} steps`
    )
    const n = tokens.length
    if (hasFp32) {
      log(
        `QUALITY WebGL vs fp32 reference: prompt (all ${n}) mean KL ${(all.fp32.kl / n).toExponential(2)}, top-1 ${all.fp32.top1}/${n}; checked ${checkedFp32.n} mean KL ${(checkedFp32.kl / checkedFp32.n).toExponential(2)}, top-1 ${checkedFp32.top1}/${checkedFp32.n}; writing (decode path) mean KL ${(genFp32Kl / steps).toExponential(2)}, top-1 ${genFp32Top1}/${steps}`
      )
    }
    log(
      `QUALITY WebGL vs main reference: prompt (all ${n}) mean KL ${(all.main.kl / n).toExponential(2)}, top-1 ${all.main.top1}/${n}; writing mean KL ${(genKl / steps).toExponential(2)}, top-1 ${genAgree}/${steps}`
    )
    // Rewind: back to the last snapshot inside the prompt (the decode steps
    // above have since moved the sliding layers' rings on), read the rest of
    // the prompt again, and check the last position's logits.
    const back = engine.rewind(tokens.length - 1)
    const again = await engine.forward(tokens.slice(back))
    const r = compareLogits(
      again,
      await refRows("logits.bin", V, tokens.length - 1, 1)
    )
    log(
      `REWIND to ${back}, ${tokens.length - back} tokens read again: KL ${r.kl.toExponential(2)}  top1 ${r.top1 ? "same" : "DIFFERENT"}  top5 ${r.top5}/5`
    )
  }
  log(
    `SUMMARY: top-1 agreement ${agree}/${checked}, mean KL ${(klSum / checked).toExponential(2)}`
  )
  if (worstByLayer.size) {
    const worst = [...worstByLayer.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
    log(
      `worst tensors: ${worst.map(([k, v]) => `${k} ${v.toExponential(2)}`).join(", ")}`
    )
  }

  // Speed: the whole prompt again from an empty cache, no checks.
  engine.reset()
  await engine.gpu.finish()
  const t1 = performance.now()
  const logits = await engine.forward(tokens)
  const ms = performance.now() - t1
  log(
    `SPEED: ${tokens.length} tokens in ${ms.toFixed(0)} ms = ${((tokens.length / ms) * 1000).toFixed(1)} tokens/s (batch ${params.batch}), next token ${argmax(logits)}`
  )
  void D
}

/**
 * ?attn=1: every attention layer's output against the CPU's, from the
 * GPU's own queries, cache and gates (any model, no reference needed), so
 * a GPU that gets attention wrong shows where.
 */
async function attentionCheck(engine: Engine, prompt: Array<number>) {
  const c = engine.config
  const hd = c.headDim
  const group = c.numHeads / c.numKvHeads
  const kvDims = c.numKvHeads * hd
  const gateAt = (c.numHeads + 2 * c.numKvHeads) * hd
  type Got = { data: Float32Array; rows: number; dims: number; offset: number }
  const seen = new Map<number, Partial<Record<string, Got>>>()
  const worst = new Map<number, { rel: number; row: number; n: number; err: number; ref: number; nan: number; nanRows: Array<number> }>()
  engine.reset()
  await engine.forward(prompt, async (layer, name, read) => {
    if (!["q", "qkvg", "attn_out", "kv"].includes(name)) return
    const got = seen.get(layer) ?? {}
    got[name] = await read()
    seen.set(layer, got)
    if (name !== "kv") return
    const { q, qkvg, attn_out: out, kv } = got as Record<string, Got>
    const w = worst.get(layer) ?? { rel: 0, row: -1, n: 0, err: 0, ref: 0, nan: 0, nanRows: [] }
    const sliding = c.layerTypes[layer] === "sliding_attention"
    const want = new Float32Array(hd)
    for (let m = 0; m < q.rows; m++) {
      const pos = q.offset + m
      const j0 = sliding ? Math.max(0, pos - c.slidingWindow + 1) : 0
      let rowErr = 0
      let rowRef = 0
      const nan0 = w.nan
      for (let h = 0; h < c.numHeads; h++) {
        const kh = Math.floor(h / group)
        const qo = m * q.dims + h * hd
        const scores = new Float64Array(pos - j0 + 1)
        let mx = -Infinity
        for (let j = j0; j <= pos; j++) {
          let s = 0
          const ko = j * kv.dims + kh * hd
          for (let d = 0; d < hd; d++) s += q.data[qo + d] * kv.data[ko + d]
          scores[j - j0] = s
          mx = Math.max(mx, s)
        }
        let l = 0
        want.fill(0)
        for (let j = j0; j <= pos; j++) {
          const e = Math.exp(scores[j - j0] - mx)
          l += e
          const vo = j * kv.dims + kvDims + kh * hd
          for (let d = 0; d < hd; d++) want[d] += e * kv.data[vo + d]
        }
        const gate = (d: number) =>
          c.attentionGate
            ? 1 /
              (1 +
                Math.exp(
                  -qkvg.data[
                    m * qkvg.dims + gateAt + (c.gatePerDim ? h * hd + d : h)
                  ]
                ))
            : 1
        for (let d = 0; d < hd; d++) {
          const ref = (want[d] / l) * gate(d)
          const g = out.data[m * out.dims + h * hd + d]
          if (!Number.isFinite(g)) w.nan++
          rowErr += (g - ref) ** 2
          rowRef += ref * ref
        }
      }
      if (w.nan > nan0) {
        w.nanRows.push(pos)
        continue
      }
      w.err += rowErr
      w.ref += rowRef
      w.n++
      const rel = Math.sqrt(rowErr / Math.max(rowRef, 1e-30))
      if (!(rel <= w.rel)) {
        w.rel = rel
        w.row = pos
      }
    }
    worst.set(layer, w)
    seen.delete(layer)
  })
  for (const [layer, w] of worst) {
    log(
      `ATTN layer ${layer}: rel ${Math.sqrt(w.err / w.ref).toExponential(2)} over ${w.n} finite rows, worst ${w.rel.toExponential(2)} at position ${w.row}${w.nan ? `; ${w.nan} non-finite values in ${w.nanRows.length} rows, positions ${w.nanRows[0]}..${w.nanRows[w.nanRows.length - 1]}` : ""}`
    )
  }
  engine.reset()
}

/** Without reference tensors: a chat prompt, and a greedy reply decoded. */
/** See ?formats in smoke. */
async function formats(engine: Engine, headOnly: boolean) {
  type Mat = {
    N: number
    K: number
    bits: number
    rgba4: boolean
    packed: boolean
    quants: Texture
    scales: Texture
    zeros: Texture | null
    blocks: number
    rowsPerColumn: number
    rowTexels: number
  }
  type Internals = {
    buffers: { normed: Texture; residual: Array<Texture> }
    layers: Array<{ conv?: { inProj: Mat }; gateUp: Mat; down: Mat }>
    embedding: Mat
    allocateMatrix(N: number, K: number, bits: number, zeros: boolean, rgba4: boolean, layer: boolean): Mat
    writeMatrix(gm: Mat, m: unknown, row0: number): void
    splitPartials(a: Texture, w: Mat, rows: number): number
    f16Scratch(): { w: Texture; hd: number } | false
    scalesOf(w: Mat, source: string): string
    headQ6K(e: Mat, rows: number, sum: boolean): unknown
    headRgba4(e: Mat, rows: number, scaledRow0: undefined, sum: boolean): unknown
  }
  const e = engine as unknown as Internals
  await engine.warmUp()
  const gpu = engine.gpu
  const made: Array<Texture> = []
  const scratch = gpu.texture(WebGL2RenderingContext.RGBA32F, 1, 1)
  made.push(scratch)
  // Each timed pass then a 1-texel copy into another texture: every pass
  // its own render pass (see the MATMUL profile).
  const copy = () =>
    gpu.run({
      program: gpu.program(K.COPY),
      inputs: { uX: e.buffers.residual[0] },
      output: scratch,
      rect: { x: 0, y: 0, width: 1, height: 1 }
    })
  /** Random 4-bit weights; zero points of 8 if `zeros` (as MatMulNBits'). */
  const fake = (N: number, Kd: number, zeros: boolean) => {
    let seed = 7
    const quants = new Uint32Array(N * (Kd / 32) * 4)
    for (let i = 0; i < quants.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0
      quants[i] = seed
    }
    return {
      N,
      K: Kd,
      bits: 4,
      quants,
      scales: new Uint16Array(N * (Kd / 32)).fill(0x2000),
      zeros: zeros ? new Uint8Array(N * (Kd / 32)).fill(8) : null
    }
  }
  /** An RGBA4 matrix: a layer's (scales and zero points packed if it has them) or the head's. */
  const build = (N: number, Kd: number, zeros: boolean, layer = true) => {
    const gm = e.allocateMatrix(N, Kd, 4, zeros, true, layer)
    e.writeMatrix(gm, fake(N, Kd, zeros), 0)
    for (const t of [gm.quants, gm.scales, gm.zeros]) if (t) made.push(t)
    return gm
  }
  const f = e.f16Scratch()
  const decode = (w: Mat) => () => {
    e.splitPartials(e.buffers.normed, w, 1)
    copy()
  }
  const dequant = (w: Mat) => () => {
    if (!f) return
    const kq = w.K / 4
    gpu.run({
      name: "dequant",
      program: gpu.program(e.scalesOf(w, K.dequantRgba4({ zeros: !!w.zeros || w.packed }))),
      inputs: { uW: w.quants, uS: w.scales, ...(w.zeros && { uZ: w.zeros }) },
      uniforms: {
        uKb: { int: w.blocks },
        uH: { int: w.rowsPerColumn },
        uRowTexels: { int: w.rowTexels },
        uKq: { int: kq },
        uHd: { int: f.hd },
        uN: { int: w.N }
      },
      output: f.w,
      rect: { x: 0, y: 0, width: Math.ceil(w.N / f.hd) * kq, height: Math.min(f.hd, w.N) }
    })
    copy()
  }
  /** Each case's median µs per pass: rounds of n passes, cases in rotating order. */
  const race = async (label: string, cases: Array<[string, () => void]>, n: number, rounds = 7) => {
    for (const [, run] of cases) run()
    await gpu.finish()
    const times = cases.map(() => [] as Array<number>)
    for (let round = 0; round < rounds; round++) {
      for (let j = 0; j < cases.length; j++) {
        const i = (j + round) % cases.length
        const t = performance.now()
        for (let k = 0; k < n; k++) cases[i][1]()
        await gpu.finish()
        times[i].push(((performance.now() - t) / n) * 1000)
      }
    }
    const med = (xs: Array<number>) => [...xs].sort((a, b) => a - b)[xs.length >> 1]
    log(
      `FORMATS ${label}: ` +
        cases.map(([name], i) => `${name} ${med(times[i]).toFixed(0)}`).join(", ") +
        " µs (median)"
    )
  }
  const floorCase: [string, () => void] = ["copy only", copy]
  const real = e.layers[0]
  const shapes: Array<[string, Mat]> = [
    ["gate_up", real.gateUp],
    ["down", real.down],
    ...(real.conv ? [["in_proj", real.conv.inProj] as [string, Mat]] : [])
  ]
  for (const [name, w] of headOnly ? [] : shapes) {
    const kinds: Array<[string, Mat]> = [
      [`real(${w.packed ? "packed" : w.zeros ? "zeros" : "no zeros"})`, w],
      ["no zeros (Q4_0)", build(w.N, w.K, false)],
      ["packed (MatMulNBits)", build(w.N, w.K, true)]
    ]
    await race(`${name} ${w.N}x${w.K} writing`, [floorCase, ...kinds.map(([k, m]) => [k, decode(m)] as [string, () => void])], 32)
    if (f) await race(`${name} prompt dequant`, kinds.map(([k, m]) => [k, dequant(m)] as [string, () => void]), 8)
  }
  // The head: this model's (at each split) against a 4-bit RGBA4 one of
  // the same shape (as the ONNX build's: zero points in their own texture).
  const emb = e.embedding
  const head = (m: Mat) => () => {
    if (m.rgba4) e.headRgba4(m, 1, undefined, false)
    else e.headQ6K(m, 1, false)
    copy()
  }
  const heads: Array<[string, () => void]> = [floorCase]
  for (const split of [1, 2, 4]) {
    heads.push([`own (${emb.bits}-bit) split ${split}`, () => {
      const saved = [TUNING.headSplit, TUNING.q6HeadSplit]
      TUNING.headSplit = TUNING.q6HeadSplit = split
      head(emb)()
      ;[TUNING.headSplit, TUNING.q6HeadSplit] = saved
    }])
  }
  if (!emb.rgba4) heads.push(["4-bit RGBA4", head(build(emb.N, emb.K, true, false))])
  await race("head", heads, 8)
  for (const t of made) gpu.delete(t)
}

async function smoke(params: {
  model: string
  format?: "gguf" | "onnx"
  /** The ONNX build's directory on the server (default onnx-community). */
  onnx?: string
  batch: number
  precision: "highp" | "mediump"
  question?: string
  /** Pad the question to about this many prompt tokens, to time prompt reading. */
  length?: number
  skip?: Array<string>
  /** With skip: time writing steps from a cache of this many tokens (and leave out the prompt profile). */
  decodeAt?: number
  /** With skip: the prompt profile in alternated rounds (heat-fair). */
  alternate?: boolean
  texels?: "bytes" | "words"
  ab?: string
  abDecode?: string
  /** knob:a,b: attention's passes alone from a cache of decodeAt tokens, values alternating. */
  attnab?: string
  sweep?: string
  /** abDecode's and sweep's rounds, times this (a busy GPU: more rounds). */
  rounds?: number
  programs?: boolean
  chain?: boolean
}) {
  if (params.onnx) onnxDir = `/${params.onnx}`
  const dir = params.format === "onnx" ? onnxDir : "/hf"
  const [tokenizerJson, tokenizerConfig, chatTemplate] = await Promise.all([
    fetch(`${dir}/tokenizer.json`).then((r) => r.json() as Promise<object>),
    fetch(`${dir}/tokenizer_config.json`).then(
      (r) => r.json() as Promise<Record<string, unknown>>
    ),
    fetch(`${dir}/chat_template.jinja`).then((r) =>
      r.ok ? r.text() : undefined
    )
  ])
  const tokenizer = loadTokenizer({
    tokenizerJson,
    tokenizerConfig,
    chatTemplate
  })
  const canvas = new OffscreenCanvas(1, 1)
  const engine = new Engine(canvas, {
    batchSize: params.batch,
    matmulPrecision: params.precision,
    weightTexels: params.texels,
    kvBlockRows: (params as { kvRows?: number }).kvRows,
    noMrt: (params as { noMrt?: Array<"scaled" | "quad" | "conv" | "chunks"> }).noMrt
  })
  log(
    `GPU: ${engine.gpu.limits.renderer}, max texture ${engine.gpu.limits.maxTextureSize}`
  )
  // ?programs=1: what a load compiles, cold (salted sources), grouped by
  // source with its numbers blanked (variants of one kernel).
  if (params.programs) engine.gpu.salt = `\n// ${Math.random()}`
  const t0 = performance.now()
  await engine.load(await modelPieces(params))
  // ?chain=1: what chaining greedy tokens on the GPU (no readback between
  // them) could save: the worker's way (each token read back while the
  // next is read forward) against the same passes queued, one wait.
  if (params.chain) {
    await engine.warmUp()
    const E = engine as unknown as {
      forwardBatch(b: Array<number>, p: undefined, guess: { from?: number }): Promise<number>
      head(row: number): void
    }
    const prompt = Array.from({ length: 64 }, (_, i) => 1000 + i)
    for (let round = 0; round < 3; round++) {
      engine.reset()
      engine.setSeen(prompt, tokenizer.vocabSize)
      let row = await engine.forwardHidden(prompt)
      await engine.argmax(row, 1, 1.1, [], true)
      await engine.keepGuess()
      let t = performance.now()
      for (let i = 0; i < 32; i++) {
        const [token] = await engine.argmax(0, 1, 1.1, [], true)
        await engine.keepGuess()
        engine.markSeen(token)
      }
      const worker = (performance.now() - t) / 32
      engine.dropGuess()
      await engine.gpu.finish()
      t = performance.now()
      for (let i = 0; i < 32; i++) {
        await E.forwardBatch([0], undefined, { from: 0 })
        E.head(0)
      }
      await engine.gpu.finish()
      const queued = (performance.now() - t) / 32
      log(`CHAIN worker way ${worker.toFixed(2)} ms/token; forward + head queued ${queued.toFixed(2)} ms/token`)
      row = 0
    }
    return
  }
  // ?formats=1: how much each way of storing the weights costs on this
  // GPU, timed in alternation (so a phone's heating hits all alike): layer
  // matrices with Q4_0's scales (RGBA16F, no zero points) against
  // MatMulNBits' (scales and zero points packed), random and real, for
  // writing (the split matmul) and prompts (the dequantization); and the
  // output head against a 4-bit RGBA4 one of the same shape (the ONNX
  // build's). ?formats=head: the head only.
  const formatsParam = (params as { formats?: string }).formats
  if (formatsParam) {
    await formats(engine, formatsParam === "head")
    return
  }
  if (params.programs) {
    const loadMs = performance.now() - t0
    const marks: Array<[string, number]> = []
    let t = performance.now()
    await engine.warmUp()
    marks.push(["warmUp", performance.now() - t])
    t = performance.now()
    await engine.tune()
    marks.push(["tune", performance.now() - t])
    t = performance.now()
    await engine.selfCheck()
    marks.push(["selfCheck", performance.now() - t])
    // The tuner again, to see how steady its measurements are.
    for (let i = 0; i < 4; i++) {
      const picked = await engine.tune()
      log(`TUNE again ${i + 1}: ${JSON.stringify({ ...picked, ...engine.tuneReport })}`)
    }
    const c = engine.gpu.compiled
    log(
      `PROGRAMS ${c.count} in ${c.ms.toFixed(0)} ms; load ${loadMs.toFixed(0)} ms, ${marks.map(([n, ms]) => `${n} ${ms.toFixed(0)} ms`).join(", ")}; warm-up steps ${JSON.stringify(engine.warmCounts)}`
    )
    const groups = new Map<string, { n: number; ms: number; head: string; len: number }>()
    for (const [source, ms] of c.times) {
      const key = source.replace(/\d+(\.\d+)?/g, "N")
      const head = source
        .split("\n")
        .filter((l) => l.startsWith("uniform") || l.startsWith("out ") || l.startsWith("layout"))
        .map((l) => l.replace(/^uniform \w+ /, "").replace(/;$/, ""))
        .join(" ")
        .slice(0, 110)
      const g = groups.get(key) ?? { n: 0, ms: 0, head, len: source.length }
      g.n++
      g.ms += ms
      groups.set(key, g)
    }
    for (const g of [...groups.values()].sort((a, b) => b.ms - a.ms))
      log(`PROGRAM GROUP ${g.n}× ${g.ms.toFixed(0)} ms (${g.len} chars): ${g.head}`)
    // The slowest again on an idle GPU, freshly salted: compile alone, or
    // a wait for earlier GPU work counted in?
    const slowest = [...c.times].sort((x, y) => y[1] - x[1]).slice(0, 4)
    for (const [source, ms] of slowest) {
      await engine.gpu.finish()
      engine.gpu.salt = `\n// ${Math.random()}`
      const t2 = performance.now()
      engine.gpu.program(`${source}\n// again`)
      log(`RECOMPILE idle: ${(performance.now() - t2).toFixed(0)} ms (was ${ms.toFixed(0)} ms): ${source.split("\n").filter((l) => l.startsWith("uniform")).map((l) => l.split(" ")[2]).join(" ").slice(0, 80)}`)
    }
    return
  }
  {
    const c = engine.layoutChoice
    if (c)
      log(
        `LAYOUT ${c.layout} (writing matmul: RGBA4 ${c.rgba4Ms.toFixed(3)} ms, bytes ${c.bytesMs.toFixed(3)} ms)`
      )
  }
  // Attention alone: ?attnab=knob:a,b,…&decodeAt=N reads N tokens, then
  // times one writing token's attention passes (every attention layer's)
  // at 64, 512, 2,048 and N cached tokens, values alternating. Variants of
  // several knobs: attnab=default|knob:v,knob2:v|…; skip:name leaves out
  // passes of that name.
  if (params.attnab) {
    const spec = params.attnab
    const variants: Array<Array<[string, string]>> = spec.includes("|")
      ? spec.split("|").map((v) =>
          v === "default" ? [] : v.split(",").map((kv) => kv.split(":") as [string, string])
        )
      : (() => {
          const [knob, list] = spec.split(":")
          return list.split(",").map((v): Array<[string, string]> => [[knob, v]])
        })()
    const labels = variants.map((v) => v.map(([k, x]) => `${k}=${x}`).join(",") || "default")
    const T = TUNING as Record<string, number>
    const saved = { ...T }
    const at = params.decodeAt ?? 2048
    const tokens = Array.from({ length: at }, (_, i) => 1000 + (i % 5000))
    engine.reset()
    await engine.forward(tokens)
    engine.snapshot()
    type Internals = {
      layers: Array<{ type: string; attention?: unknown }>
      buffers: { qkvg: unknown }
      attention(layer: unknown, type: string, rows: number, pos0: number, split: number, qkvgIn: unknown): Promise<void>
    }
    const e = engine as unknown as Internals
    const attn = e.layers.filter((l) => l.attention)
    // One token's attention in every attention layer (nothing else of the
    // step: no matmuls, no heads), `reps` times queued, one wait.
    const reps = 32
    const timeOne = async (n: number, pos: number) => {
      Object.assign(T, saved)
      engine.gpu.skip = new Set()
      for (const [k, x] of variants[n]) {
        if (k === "skip") engine.gpu.skip = new Set([x])
        else T[k] = Number(x)
      }
      await engine.gpu.finish()
      const t = performance.now()
      for (let r = 0; r < reps; r++)
        for (const l of attn) await e.attention(l.attention, l.type, 1, pos, 0, e.buffers.qkvg)
      await engine.gpu.finish()
      return (performance.now() - t) / reps
    }
    const med = (xs: Array<number>) => [...xs].sort((x, y) => x - y)[Math.floor(xs.length / 2)]
    const attnAt = (params as { attnAt?: string }).attnAt
    const positions = attnAt
      ? attnAt.split(",").map(Number).filter((p) => p <= at)
      : [...new Set([64, 512, 1024, 2048, at].filter((p) => p <= at))]
    const rounds = Number((params as { rounds?: string }).rounds ?? 12)
    const order = variants.map((_, n) => n)
    for (const pos of positions) {
      const runs = variants.map(() => [] as Array<number>)
      for (const n of order) await timeOne(n, pos)
      for (let round = 0; round < rounds; round++)
        for (const n of round % 2 ? [...order].reverse() : order) runs[n].push(await timeOne(n, pos))
      log(
        `ATTN at ${pos}, ms per token (all ${attn.length} attention layers; median, min of ${rounds}): ` +
          order.map((n) => `${labels[n]} ${med(runs[n]).toFixed(3)} ${Math.min(...runs[n]).toFixed(3)}`).join("; ")
      )
    }
    Object.assign(T, saved)
    engine.gpu.skip = new Set()
    return
  }
  // Profile: the prompt with each kind of pass left out in turn.
  if (params.skip) {
    log(
      `textures: ${(engine.gpu.bytes / 2 ** 20).toFixed(0)} MiB (batch ${params.batch})`
    )
    const tokens = Array.from(
      { length: Math.max(params.length ?? 512, params.decodeAt ?? 0) },
      (_, i) => 1000 + (i % 5000)
    )
    engine.reset()
    await engine.forward(tokens.slice(0, 8))
    const decodeAt = params.decodeAt
    const time = async (label: string, skip: Array<string>) => {
      engine.gpu.skip = new Set(skip)
      // Best of 5 (the first also compiles anything new).
      let ms = Infinity
      for (let round = 0; round < 5; round++) {
        engine.reset()
        await engine.gpu.finish()
        const t = performance.now()
        await engine.forward(tokens)
        ms = Math.min(ms, performance.now() - t)
      }
      log(`PROFILE ${label.padEnd(16)} ${ms.toFixed(0)} ms`)
      return ms
    }
    if (!decodeAt && params.alternate) {
      // Alternated rounds, one prompt each, best of each: heat slows every
      // configuration alike.
      const configs: Array<[string, Array<string>]> = [
        ["everything", []],
        ...params.skip.map((n): [string, Array<string>] => [`without ${n}`, [n]])
      ]
      const best = new Map<string, number>()
      for (let round = 0; round < 3; round++)
        for (const [label, skip] of configs) {
          engine.gpu.skip = new Set(skip)
          engine.reset()
          await engine.gpu.finish()
          const t = performance.now()
          await engine.forward(tokens)
          const ms = performance.now() - t
          log(`PROFILE ${label} (round ${round + 1}) ${ms.toFixed(0)} ms`)
          best.set(label, Math.min(best.get(label) ?? Infinity, ms))
        }
      engine.gpu.skip = new Set()
      const all = best.get("everything") ?? Infinity
      log(
        `PROMPT OF ${tokens.length}, best ms over 3 alternated rounds: everything ${all.toFixed(0)} (${((tokens.length / all) * 1000).toFixed(0)} tok/s); ` +
          params.skip
            .map((n) => {
              const d = all - (best.get(`without ${n}`) ?? all)
              return `${n} ${d.toFixed(0)} (${((d / all) * 100).toFixed(0)}%)`
            })
            .join(", ")
      )
    } else if (!decodeAt) {
      const all = await time("everything", [])
      for (const name of params.skip) {
        const ms = await time(`without ${name}`, [name])
        log(
          `  ${name}: ${(all - ms).toFixed(0)} ms (${(((all - ms) / all) * 100).toFixed(0)}%)`
        )
      }
      await time("everything again", [])
    } else {
      // The long cache once, kept as a snapshot each writing timing rewinds to.
      engine.reset()
      const t = performance.now()
      await engine.forward(tokens.slice(0, decodeAt))
      engine.snapshot()
      log(`DECODE cache of ${decodeAt} tokens read in ${(performance.now() - t).toFixed(0)} ms`)
    }
    // Writing: single-token steps, each with its logits read back.
    const step = async (
      label: string,
      skip: Array<string>,
      readLogits = true
    ) => {
      engine.gpu.skip = new Set(skip)
      if (decodeAt) engine.rewind(decodeAt)
      else {
        engine.reset()
        await engine.forward(tokens.slice(0, 64))
      }
      const draws = engine.gpu.draws
      const t = performance.now()
      for (let i = 0; i < 16; i++) {
        if (readLogits) await engine.forward([tokens[i]])
        else {
          await engine.forwardNoLogits([tokens[i]])
          await engine.gpu.finish()
        }
      }
      const ms = (performance.now() - t) / 16
      // GPU throughput: queued, one wait (best of 3 rounds of 16).
      let gpuMs = Infinity
      for (let round = 0; round < 3; round++) {
        await engine.gpu.finish()
        const tg = performance.now()
        for (let i = 0; i < 16; i++) await engine.forwardNoLogits([tokens[i]])
        await engine.gpu.finish()
        gpuMs = Math.min(gpuMs, (performance.now() - tg) / 16)
      }
      log(
        `DECODE ${label.padEnd(22)} ${ms.toFixed(1)} ms/token, GPU ${gpuMs.toFixed(2)} ms/token, ${((engine.gpu.draws - draws) / 16).toFixed(0)} draws/token`
      )
      return gpuMs
    }
    const full = await step("everything", [])
    {
      // Each decode matmul alone: 64 passes back to back (no readback).
      type Internals = {
        buffers: { normed: unknown; partial: unknown; rms: unknown; residual: Array<unknown> }
        layers: Array<{
          conv?: { inProj: unknown; outProj: unknown }
          attention?: { qkvg: unknown; o: unknown }
          gateUp: unknown
          down: unknown
        }>
        splitPartials(a: unknown, w: unknown, rows: number): number
        rms(x: unknown, row0: number, rows: number, split?: number): void
      }
      const e = engine as unknown as Internals
      const convLayer = e.layers.find((l) => l.conv)
      const attnLayer = e.layers.find((l) => l.attention)
      const mats: Array<[string, unknown]> = [
        ["in_proj", convLayer?.conv?.inProj],
        ["out_proj", convLayer?.conv?.outProj],
        ["qkvg", attnLayer?.attention?.qkvg],
        ["o", attnLayer?.attention?.o],
        ["gate_up", e.layers[0].gateUp],
        ["down", e.layers[0].down]
      ]
      const per = async (run: () => void) => {
        run()
        await engine.gpu.finish()
        let best = Infinity
        for (let round = 0; round < 3; round++) {
          const t = performance.now()
          for (let i = 0; i < 64; i++) run()
          await engine.gpu.finish()
          best = Math.min(best, ((performance.now() - t) / 64) * 1000)
        }
        return best
      }
      // Each timed pass alternates with a 1-texel copy into another texture,
      // so every pass is its own render pass (repeated draws into one
      // target let the GPU skip all but the last: hidden surface removal).
      const scratch = engine.gpu.texture(WebGL2RenderingContext.RGBA32F, 1, 1)
      const copy = () =>
        engine.gpu.run({
          program: engine.gpu.program(K.COPY),
          inputs: { uX: e.buffers.residual[0] as typeof scratch },
          output: scratch,
          rect: { x: 0, y: 0, width: 1, height: 1 }
        })
      const floor = await per(() => {
        e.rms(e.buffers.residual[0], 0, 1)
        copy()
      })
      const parts: Array<string> = [`2 tiny passes ${floor.toFixed(0)}`]
      for (const [name, w] of mats) {
        if (!w) continue
        const t = await per(() => {
          e.splitPartials(e.buffers.normed, w, 1)
          copy()
        })
        parts.push(`${name} +${(t - floor / 2).toFixed(0)}`)
      }
      log(`MATMUL µs (each with its own pass): ${parts.join(", ")}`)
    }
    {
      // Fragment work per kind of pass: each drawn twice (same target, no
      // new render pass), GPU time added. Best of 3 rounds of 16 tokens.
      const gpuTime = async () => {
        let best = Infinity
        for (let round = 0; round < 5; round++) {
          await engine.gpu.finish()
          const t = performance.now()
          for (let i = 0; i < 16; i++) await engine.forwardNoLogits([tokens[i]])
          await engine.gpu.finish()
          best = Math.min(best, (performance.now() - t) / 16)
        }
        return best
      }
      engine.gpu.repeatTimes = 4
      const base = await gpuTime()
      const parts: Array<string> = []
      for (const name of ["matmul", "rms", "add", "swiglu", "heads", "conv", "scores", "attend"]) {
        engine.gpu.repeat = new Set([name])
        parts.push(`${name} ${((await gpuTime() - base) / 3).toFixed(2)}`)
      }
      engine.gpu.repeat = new Set()
      log(`WORK (ms per token, fragments only; base ${base.toFixed(2)}): ${parts.join(", ")}`)
    }
    {
      // JS issue time: forwards queued, timed before the wait.
      await engine.gpu.finish()
      const ti = performance.now()
      for (let i = 0; i < 16; i++) await engine.forwardNoLogits([tokens[i]])
      const issue = (performance.now() - ti) / 16
      await engine.gpu.finish()
      const total = (performance.now() - ti) / 16
      log(`ISSUE: ${issue.toFixed(2)} ms/token in JS; ${total.toFixed(2)} ms/token with the wait`)
    }
    {
      // Which passes a writing step starts render passes for.
      const trace: Array<string> = []
      engine.gpu.trace = trace
      const drawTrace = new Map<string, number>()
      engine.gpu.drawTrace = drawTrace
      const before = engine.gpu.passes
      await engine.forward([tokens[0]])
      engine.gpu.trace = null
      engine.gpu.drawTrace = null
      log(
        `DRAWS per writing step: ` +
          [...drawTrace].sort((a, b) => b[1] - a[1]).map(([n, c]) => `${n} ${c}`).join(", ")
      )
      const counts = new Map<string, number>()
      for (const name of trace) counts.set(name, (counts.get(name) ?? 0) + 1)
      log(
        `PASSES per writing step: ${engine.gpu.passes - before}; ` +
          [...counts].sort((a, b) => b[1] - a[1]).map(([n, c]) => `${n} ${c}`).join(", ")
      )
    }
    await step("no logits readback", [], false)
    if (decodeAt) {
      // Alternated rounds, best of each: a phone that heats up slows every
      // configuration alike instead of the ones timed last.
      const configs: Array<[string, Array<string>]> = [
        ["everything", []],
        ...params.skip.map((n): [string, Array<string>] => [`without ${n}`, [n]])
      ]
      const best = new Map<string, number>()
      for (let round = 0; round < 4; round++)
        for (const [label, skip] of configs) {
          const ms = await step(`${label} (round ${round + 1})`, skip)
          best.set(label, Math.min(best.get(label) ?? Infinity, ms))
        }
      const all = best.get("everything") ?? Infinity
      log(
        `DECODE AT ${decodeAt}, best GPU ms/token over 4 alternated rounds: everything ${all.toFixed(2)}; ` +
          params.skip
            .map((n) => `${n} ${(all - (best.get(`without ${n}`) ?? all)).toFixed(2)}`)
            .join(", ")
      )
    } else
      for (const name of params.skip) {
        const ms = await step(`without ${name}`, [name])
        log(`  ${name}: ${(full - ms).toFixed(1)} ms`)
      }
    engine.gpu.skip = new Set()
    const t = performance.now()
    for (let i = 0; i < 16; i++) await engine.logits(0)
    log(
      `DECODE output head + readback alone: ${((performance.now() - t) / 16).toFixed(1)} ms`
    )
    {
      const head = (engine as unknown as { head(row: number): void }).head.bind(engine)
      const savedHeadSplit = TUNING.headSplit
      const savedQ6 = TUNING.q6HeadSplit
      for (const split of [1, 2, 4, 8, 1]) {
        TUNING.headSplit = split
        TUNING.q6HeadSplit = split
        head(0)
        await engine.gpu.finish()
        const th = performance.now()
        for (let i = 0; i < 64; i++) head(0)
        await engine.gpu.finish()
        log(`HEAD split ${split}: ${((performance.now() - th) / 64).toFixed(2)} ms per head`)
      }
      TUNING.headSplit = savedHeadSplit
      TUNING.q6HeadSplit = savedQ6
    }
    const tc = performance.now()
    for (let i = 0; i < 16; i++) await engine.candidates(0, 50, 1.05)
    log(
      `DECODE head + top-50 pick + readback alone: ${((performance.now() - tc) / 16).toFixed(1)} ms`
    )
    {
      engine.gpu.skip = new Set(["pick"])
      await engine.gpu.finish()
      const th = performance.now()
      for (let i = 0; i < 16; i++) {
        await engine.candidates(0, 50, 1.05)
      }
      log(
        `DECODE head only (pick skipped) + readback: ${((performance.now() - th) / 16).toFixed(1)} ms`
      )
      engine.gpu.skip = new Set()
    }
    const t2 = performance.now()
    for (let i = 0; i < 16; i++) await engine.gpu.finish()
    log(
      `DECODE empty sync alone: ${((performance.now() - t2) / 16).toFixed(1)} ms`
    )
    const probe = engine.gpu.texture(WebGL2RenderingContext.RGBA32F, 1, 1)
    const t3 = performance.now()
    for (let i = 0; i < 16; i++) engine.gpu.readNow(probe)
    log(
      `DECODE blocking 1-pixel read alone: ${((performance.now() - t3) / 16).toFixed(2)} ms`
    )
    const residual = (engine as unknown as { buffers: { residual: Array<typeof probe> } }).buffers.residual[0]
    const t4 = performance.now()
    for (let i = 0; i < 16; i++) {
      await engine.forwardNoLogits([tokens[i]])
      engine.gpu.readNow(residual, { x: 0, y: 0, width: 1, height: 1 })
    }
    await engine.gpu.finish()
    log(
      `DECODE step + blocking read: ${((performance.now() - t4) / 16).toFixed(1)} ms/token`
    )
    return
  }
  log(
    `loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s, ${(engine.gpu.bytes / 2 ** 20).toFixed(0)} MiB of textures`
  )
  // The most texture bytes alive at once from here on (TEXTURES line).
  const loadedBytes = engine.gpu.bytes
  let peakBytes = loadedBytes
  {
    const gpu = engine.gpu as unknown as { texture: (...a: Array<unknown>) => unknown; bytes: number }
    const make = gpu.texture.bind(gpu)
    gpu.texture = (...args: Array<unknown>) => {
      const t = make(...args)
      peakBytes = Math.max(peakBytes, gpu.bytes)
      return t
    }
  }
  let question =
    params.question ?? "What is the capital of France? Answer in one sentence."
  const filler =
    "The river runs past the old mill, where the miller's daughter counts sacks of grain each morning before the market opens in the square. "
  const chat = () => [{ role: "user" as const, content: question }]
  const encode = () =>
    tokenizer.encodeChat(chat(), {
      addGenerationPrompt: true,
      enableThinking: false
    })
  if (params.length) {
    // Repeats of the filler from its token count (re-encoding the whole
    // prompt per repeat is quadratic), then a few more to reach the length.
    const count = (pad: string) =>
      tokenizer.encodeChat([{ role: "user", content: pad + question }], {
        addGenerationPrompt: true
      }).length
    const base = count("")
    const per = count(filler) - base
    let pad = filler.repeat(Math.max(0, Math.floor((params.length - base) / per)))
    while (count(pad) < params.length) pad += filler
    question = `${pad}\n\n${question}`
  }
  const prompt = encode()
  log(`prompt: ${prompt.length} tokens`)
  if ((params as { attn?: boolean }).attn) await attentionCheck(engine, prompt)
  // Warm up: compile every shader on a short prompt first.
  engine.reset()
  await engine.forward(prompt.slice(0, 8))
  await engine.forward(prompt.slice(8, 9))
  engine.reset()
  {
    // The worker's load-time check (see Engine.selfCheck).
    const t = performance.now()
    const error = await engine.selfCheck()
    log(`SELF CHECK: attention relative error ${error.toExponential(2)} in ${(performance.now() - t).toFixed(0)} ms`)
  }
  // ?linstate=16,32: each Gated DeltaNet layer's recurrent state after a
  // prompt batch and after the whole prompt, the recurrence run in chunks
  // of each size against a token at a time.
  const linstate = (params as { linstate?: string }).linstate
  if (linstate) {
    type Layers = { layers: Array<{ linear?: { state: Array<Parameters<typeof engine.gpu.readNow>[0]> } }> }
    const states = async (chunk: number, tokens: Array<number>) => {
      const saved = TUNING.linChunk
      TUNING.linChunk = chunk
      try {
        engine.reset()
        await engine.forward(tokens)
        await engine.gpu.finish()
        return (engine as unknown as Layers).layers.map((l) =>
          l.linear ? engine.gpu.readNow(l.linear.state[0]) : null
        )
      } finally {
        TUNING.linChunk = saved
      }
    }
    for (const [label, tokens] of [
      [`one batch (${Math.min(engine.batchSize, prompt.length)} tokens)`, prompt.slice(0, engine.batchSize)],
      [`whole prompt (${prompt.length} tokens)`, prompt]
    ] as const) {
      const ref = await states(0, [...tokens])
      for (const chunk of linstate.split(",").map(Number)) {
        const got = await states(chunk, [...tokens])
        let worstAbs = 0
        let worstRel = 0
        let worstLayer = -1
        const rels: Array<number> = []
        const byLayer: Array<string> = []
        ref.forEach((r, i) => {
          const g = got[i]
          if (!r || !g) return
          let diff = 0
          let scale = 0
          for (let j = 0; j < r.length; j++) {
            if (!Number.isFinite(g[j])) diff = Infinity
            diff = Math.max(diff, Math.abs(g[j] - r[j]))
            scale = Math.max(scale, Math.abs(r[j]))
          }
          const rel = diff / scale
          rels.push(rel)
          byLayer.push(`${i}:${rel.toExponential(1)}`)
          worstAbs = Math.max(worstAbs, diff)
          if (rel > worstRel) {
            worstRel = rel
            worstLayer = i
          }
        })
        rels.sort((a, b) => a - b)
        log(
          `LINSTATE ${label}, chunks of ${chunk} vs a token at a time: max abs error ${worstAbs.toExponential(2)}, max relative (over the layer's max |S|) ${worstRel.toExponential(2)} at layer ${worstLayer}, median layer ${rels[rels.length >> 1].toExponential(2)}; by layer ${byLayer.join(" ")}`
        )
      }
    }
    engine.reset()
  }
  // As the worker does it: candidates picked on the GPU (top 50, penalty
  // 1.1), the likeliest drawn (greedy, for a repeatable reply).
  const pick = async (row: number) => {
    const { ids, logits } = await engine.candidates(row, 50, 1.1)
    return ids[argmax(logits)]
  }
  // The prompt three times (median), each from an empty cache, with the
  // GPU's own time from a timer query where there is one.
  const gl = engine.gpu.gl
  const tq = gl.getExtension("EXT_disjoint_timer_query_webgl2") as {
    TIME_ELAPSED_EXT: number
    GPU_DISJOINT_EXT: number
  } | null
  const times: Array<number> = []
  const gpuTimes: Array<number> = []
  let token = 0
  const jankFrom = performance.timeOrigin + performance.now()
  for (let run = 0; run < 3; run++) {
    engine.reset()
    await engine.gpu.finish()
    const query = tq ? gl.createQuery() : null
    if (tq && query) gl.beginQuery(tq.TIME_ELAPSED_EXT, query)
    const t1 = performance.now()
    engine.setSeen(prompt, tokenizer.vocabSize)
    const row = await engine.forwardHidden(prompt)
    if (tq && query) gl.endQuery(tq.TIME_ELAPSED_EXT)
    token = await pick(row)
    times.push(performance.now() - t1)
    if (tq && query) {
      while (!gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE))
        await new Promise((r) => setTimeout(r, 2))
      // A disjoint (the GPU's clock jumped: power state, another context)
      // makes the result meaningless: left out.
      if (!gl.getParameter(tq.GPU_DISJOINT_EXT))
        gpuTimes.push((gl.getQueryParameter(query, gl.QUERY_RESULT) as number) / 1e6)
      gl.deleteQuery(query)
    }
  }
  // ?small=1: short batches after a 64-token prefix (follow-ups, tool
  // results), the recurrence a token at a time against in chunks, rounds
  // interleaved: where chunks start to pay (TUNING.linChunkMin).
  if ((params as { small?: boolean }).small) {
    const sizes = [2, 3, 4, 6, 8, 12, 16, 24]
    const chunk = TUNING.linChunk
    const savedMin = TUNING.linChunkMin
    TUNING.linChunkMin = 2
    const times: Record<string, Array<number>> = {}
    const once = async (n: number, c: number) => {
      TUNING.linChunk = c
      engine.reset()
      await engine.forward(prompt.slice(0, 64))
      await engine.gpu.finish()
      const t = performance.now()
      await pick(await engine.forwardHidden(prompt.slice(64, 64 + n)))
      return performance.now() - t
    }
    for (const n of sizes) for (const c of [0, chunk]) await once(n, c)
    for (let round = 0; round < 7; round++)
      for (const n of sizes)
        for (const c of [0, chunk]) (times[`${n},${c}`] ??= []).push(await once(n, c))
    TUNING.linChunk = chunk
    TUNING.linChunkMin = savedMin
    const med = (xs: Array<number>) => [...xs].sort((x, y) => x - y)[xs.length >> 1]
    for (const n of sizes)
      log(
        `SMALL ${n} tokens: a token at a time ${med(times[`${n},0`]).toFixed(2)} ms, chunks of ${chunk} ${med(times[`${n},${chunk}`]).toFixed(2)} ms`
      )
  }
  // ?abwrite=1: writing after the prompt read with the recurrence a token
  // at a time, then in chunks, rounds alternating (writing itself runs the
  // same passes either way; this checks nothing the prompt left behind
  // slows it).
  if ((params as { abwrite?: boolean }).abwrite) {
    const chunk = TUNING.linChunk
    const perToken: Record<number, Array<number>> = { 0: [], [chunk]: [] }
    for (let round = 0; round < 10; round++) {
      const c = round % 2 === 0 ? 0 : chunk
      TUNING.linChunk = c
      engine.reset()
      engine.setSeen(prompt, tokenizer.vocabSize)
      let next = await pick(await engine.forwardHidden(prompt))
      TUNING.linChunk = chunk
      const t = performance.now()
      for (let i = 0; i < 32; i++) next = await pick(await engine.forwardHidden([next]))
      perToken[c].push((performance.now() - t) / 32)
    }
    TUNING.linChunk = chunk
    const med = (xs: Array<number>) => [...xs].sort((x, y) => x - y)[xs.length >> 1]
    log(
      `ABWRITE after a token-at-a-time prompt ${med(perToken[0]).toFixed(2)} ms/token (${perToken[0].map((t) => t.toFixed(1)).join(" ")}); after a chunked prompt ${med(perToken[chunk]).toFixed(2)} ms/token (${perToken[chunk].map((t) => t.toFixed(1)).join(" ")})`
    )
  }
  postMessage({
    type: "jank",
    from: jankFrom,
    to: performance.timeOrigin + performance.now()
  })
  // A/B: ?ab=knob:a,b runs the prompt alternating TUNING[knob] = a and b,
  // 5 times each, and compares the medians (drift on a shared machine
  // cancels out).
  if (params.ab) {
    const [knob, values] = params.ab.split(":")
    const [a, b] = values.split(",").map(Number)
    const runs: Record<string, Array<number>> = { [a]: [], [b]: [] }
    const original = (TUNING as Record<string, number>)[knob]
    // One untimed run of each first: new settings may compile programs.
    for (const v of [a, b]) {
      ;(TUNING as Record<string, number>)[knob] = v
      engine.reset()
      await pick(await engine.forwardHidden(prompt))
    }
    for (let i = 0; i < 10; i++) {
      const v = i % 2 === 0 ? a : b
      ;(TUNING as Record<string, number>)[knob] = v
      engine.reset()
      await engine.gpu.finish()
      const t = performance.now()
      await pick(await engine.forwardHidden(prompt))
      runs[v].push(performance.now() - t)
    }
    ;(TUNING as Record<string, number>)[knob] = original
    const med = (xs: Array<number>) => [...xs].sort((x, y) => x - y)[2]
    log(
      `AB ${knob}=${a}: ${med(runs[a]).toFixed(1)} ms (${runs[a].map((t) => t.toFixed(0)).join(" ")}); ${knob}=${b}: ${med(runs[b]).toFixed(1)} ms (${runs[b].map((t) => t.toFixed(0)).join(" ")})`
    )
  }
  // The same for writing: ?abDecode=knob:a,b, 16 steps per value, 4 rounds.
  if (params.abDecode) {
    const [knob, values] = params.abDecode.split(":")
    const [a, b] = values.split(",").map(Number)
    const perToken: Record<string, Array<number>> = { [a]: [], [b]: [] }
    const original = (TUNING as Record<string, number>)[knob]
    engine.reset()
    let next = await pick(await engine.forwardHidden(prompt))
    const reps = Math.max(1, params.rounds ?? 1)
    for (let i = 0; i < 8 * reps; i++) {
      const v = i % 2 === 0 ? a : b
      ;(TUNING as Record<string, number>)[knob] = v
      const t = performance.now()
      for (let s2 = 0; s2 < 16; s2++) next = await pick(await engine.forwardHidden([next]))
      perToken[v].push((performance.now() - t) / 16)
    }
    ;(TUNING as Record<string, number>)[knob] = original
    const med = (xs: Array<number>) => [...xs].sort((x, y) => x - y)[Math.floor(xs.length / 2)]
    log(
      `AB DECODE ${knob}=${a}: ${med(perToken[a]).toFixed(2)} ms/token (${perToken[a].map((t) => t.toFixed(1)).join(" ")}); ${knob}=${b}: ${med(perToken[b]).toFixed(2)} ms/token (${perToken[b].map((t) => t.toFixed(1)).join(" ")})`
    )
    // GPU throughput: 16 single-token forwards queued with no readback in
    // between, one wait at the end (CPU timing noise mostly drops out).
    const gpuTok: Record<string, Array<number>> = { [a]: [], [b]: [] }
    for (let i = 0; i < 12 * reps; i++) {
      const v = i % 2 === 0 ? a : b
      ;(TUNING as Record<string, number>)[knob] = v
      await engine.gpu.finish()
      const t = performance.now()
      for (let s2 = 0; s2 < 16; s2++) await engine.forwardNoLogits([next])
      await engine.gpu.finish()
      gpuTok[v].push((performance.now() - t) / 16)
    }
    ;(TUNING as Record<string, number>)[knob] = original
    log(
      `AB GPU ${knob}=${a}: ${med(gpuTok[a]).toFixed(2)} ms/token, best ${Math.min(...gpuTok[a]).toFixed(2)} (${gpuTok[a].map((t) => t.toFixed(1)).join(" ")}); ${knob}=${b}: ${med(gpuTok[b]).toFixed(2)} ms/token, best ${Math.min(...gpuTok[b]).toFixed(2)} (${gpuTok[b].map((t) => t.toFixed(1)).join(" ")})`
    )
    // Render passes a writing step starts with each value.
    const passes = async (v: number) => {
      ;(TUNING as Record<string, number>)[knob] = v
      const before = engine.gpu.passes
      await engine.forwardNoLogits([next])
      return engine.gpu.passes - before
    }
    const pa = await passes(a)
    const pb = await passes(b)
    ;(TUNING as Record<string, number>)[knob] = original
    await engine.gpu.finish()
    log(`AB PASSES per writing step ${knob}=${a}: ${pa}; ${knob}=${b}: ${pb}`)
  }
  // Sweeps: ?sweep=knob:v1,v2,…;knob2:… times each value of each knob
  // (others at their defaults) on the prompt, its first 40 tokens, and
  // writing (GPU time of 16 queued steps), rounds interleaved, medians.
  // ?tuneab=knob:a,b: Engine.tune run with each value of a TUNING knob in
  // turn, 3 rounds, printing what it picked and measured each time.
  const tuneab = (params as { tuneab?: string }).tuneab
  if (tuneab) {
    const T = TUNING as Record<string, number>
    const [knob, list] = tuneab.split(":")
    const original = T[knob]
    for (let round = 0; round < 3; round++)
      for (const v of list.split(",").map(Number)) {
        T[knob] = v
        const t = performance.now()
        const picked = await engine.tune()
        log(
          `TUNEAB ${knob}=${v} (round ${round + 1}, ${(performance.now() - t).toFixed(0)} ms): ${JSON.stringify({ ...picked, ...engine.tuneReport })}`
        )
      }
    T[knob] = original
    engine.tuned = { shortSplit: null, f16Matmul: null, f16Pack: null }
  }
  if (params.sweep) {
    const T = TUNING as Record<string, number>
    const med = (xs: Array<number>) => [...xs].sort((x, y) => x - y)[Math.floor(xs.length / 2)]
    for (const spec of params.sweep.split(";")) {
      const [knob, list] = spec.split(":")
      const values = list.split(",").map(Number)
      const original = T[knob]
      const long: Record<number, Array<number>> = {}
      const short: Record<number, Array<number>> = {}
      const write: Record<number, Array<number>> = {}
      for (const v of values) {
        long[v] = []
        short[v] = []
        write[v] = []
      }
      const once = async (v: number, timed: boolean) => {
        T[knob] = v
        engine.reset()
        await engine.gpu.finish()
        let t = performance.now()
        await pick(await engine.forwardHidden(prompt.slice(0, 40)))
        if (timed) short[v].push(performance.now() - t)
        engine.reset()
        await engine.gpu.finish()
        t = performance.now()
        const next = await pick(await engine.forwardHidden(prompt))
        if (timed) long[v].push(performance.now() - t)
        await engine.gpu.finish()
        t = performance.now()
        for (let s2 = 0; s2 < 16; s2++) await engine.forwardNoLogits([next])
        await engine.gpu.finish()
        if (timed) write[v].push((performance.now() - t) / 16)
      }
      // An untimed round first: new settings may compile programs.
      for (const v of values) await once(v, false)
      const rounds = 5 * Math.max(1, params.rounds ?? 1)
      for (let round = 0; round < rounds; round++)
        for (const v of round % 2 ? [...values].reverse() : values) await once(v, true)
      T[knob] = original
      for (const v of values)
        log(
          `SWEEP ${knob}=${v}${v === original ? " (default)" : ""}: prompt ${prompt.length} ${med(long[v]).toFixed(1)} ms (best ${Math.min(...long[v]).toFixed(1)}), prompt 40 ${med(short[v]).toFixed(1)} ms (best ${Math.min(...short[v]).toFixed(1)}), writing GPU ${med(write[v]).toFixed(2)} ms/token (best ${Math.min(...write[v]).toFixed(2)})`
        )
    }
  }
  const checks = (params as { checks?: boolean }).checks !== false
  if ((params as { anchor?: boolean }).anchor && engine.canSaveInside) {
    // ?anchor=1: a snapshot saved from inside a batch (Engine.forwardHidden's
    // saveAt, 7 tokens before the end, as a follow-up's anchor) against
    // reading the prompt plainly: the batch's own logits (its chunks start
    // shorter so one ends there), then the rest read again from it.
    const p = prompt.slice(-Math.min(prompt.length, engine.capacity))
    const at = p.length - 7
    engine.reset()
    const want = await engine.forward(p)
    engine.reset()
    const own = await engine.logits(await engine.forwardHidden(p, { saveAt: at }))
    const back = engine.rewind(at)
    const again = await engine.logits(await engine.forwardHidden(p.slice(back)))
    const a = compareLogits(own, want)
    const b = compareLogits(again, want)
    log(
      `ANCHOR CHECK (${p.length} tokens, saved after ${at}, resumed at ${back}): the batch itself KL ${a.kl.toExponential(2)}, top-1 ${a.top1 ? "same" : "DIFFERENT"}; resumed KL ${b.kl.toExponential(2)}, top-1 ${b.top1 ? "same" : "DIFFERENT"}`
    )
    engine.reset()
  }
  const compare = (params as { compare?: string }).compare
  if (compare) {
    // ?compare=knob:a,b: the prompt and 16 writing steps with TUNING[knob]
    // = a, then b, logits compared step by step.
    const [knob, values] = compare.split(":")
    const [a, b] = values.split(",").map(Number)
    const run = async (v: number) => {
      const saved = (TUNING as Record<string, number>)[knob]
      ;(TUNING as Record<string, number>)[knob] = v
      try {
        engine.reset()
        const out: Array<Float32Array> = [await engine.forward(prompt)]
        for (let i = 0; i < 16; i++) out.push(await engine.forward([1000 + i]))
        // Draft-sized batches too (a few rows: writing's path), row by row.
        for (const n of [3, 8]) {
          const last = await engine.forwardHidden(Array.from({ length: n }, (_, i) => 2000 + i))
          for (let r = last - n + 1; r <= last; r++) out.push((await engine.logits(r)).slice())
        }
        return out
      } finally {
        ;(TUNING as Record<string, number>)[knob] = saved
      }
    }
    const ra = await run(a)
    const rb = await run(b)
    let worst = 0
    let same = 0
    for (let i = 0; i < ra.length; i++) {
      const r = compareLogits(rb[i], ra[i])
      worst = Math.max(worst, r.kl)
      if (r.top1) same++
    }
    log(
      `COMPARE ${knob}=${a} vs ${b} over ${prompt.length} tokens + 16 steps + batches of 3 and 8: worst KL ${worst.toExponential(2)}, top-1 same ${same}/${ra.length}`
    )
    engine.reset()
  }
  if (prompt.length > 1000 && checks) {
    // Chunked attention (long key ranges) against the one-pass kernel: the
    // same prompt and 16 writing steps, logits compared step by step.
    const run = async (chunkTexels: number) => {
      const saved = TUNING.attendChunkTexels
      TUNING.attendChunkTexels = chunkTexels
      engine.reset()
      const out: Array<Float32Array> = [await engine.forward(prompt)]
      for (let i = 0; i < 16; i++) out.push(await engine.forward([1000 + i]))
      TUNING.attendChunkTexels = saved
      return out
    }
    const plain = await run(0)
    const chunked = await run(64)
    let worst = 0
    let same = 0
    for (let i = 0; i < plain.length; i++) {
      const r = compareLogits(chunked[i], plain[i])
      worst = Math.max(worst, r.kl)
      if (r.top1) same++
    }
    log(
      `CHUNK CHECK: chunked vs one-pass attention over ${prompt.length} tokens + 16 steps: worst KL ${worst.toExponential(2)}, top-1 same ${same}/${plain.length}`
    )
  }
  if (prompt.length > 1000 && checks) {
    // Segmented attention (key ranges past the scores buffer's width, each
    // segment's chunks combined) against whole rows: 512-key segments.
    const run = async (texels: number) => {
      const saved = TUNING.scoreTexels
      TUNING.scoreTexels = texels
      try {
        engine.reset()
        const out: Array<Float32Array> = [await engine.forward(prompt)]
        for (let i = 0; i < 16; i++) out.push(await engine.forward([1000 + i]))
        return out
      } finally {
        TUNING.scoreTexels = saved
      }
    }
    const whole = await run(TUNING.scoreTexels)
    const segmented = await run(128)
    let worst = 0
    let same = 0
    for (let i = 0; i < whole.length; i++) {
      const r = compareLogits(segmented[i], whole[i])
      worst = Math.max(worst, r.kl)
      if (r.top1) same++
    }
    log(
      `SEGMENT CHECK: 512-key segments vs whole rows over ${prompt.length} tokens + 16 steps: worst KL ${worst.toExponential(2)}, top-1 same ${same}/${whole.length}`
    )
  }
  if (params.ab || params.abDecode || params.sweep || compare || (params as { anchor?: boolean }).anchor || (prompt.length > 1000 && checks)) {
    // The A/B runs and checks left the cache elsewhere: read the prompt again.
    engine.reset()
    engine.setSeen(prompt, tokenizer.vocabSize)
    token = await pick(await engine.forwardHidden(prompt))
  }
  const promptMs = [...times].sort((x, y) => x - y)[1]
  log(`prompt runs: ${times.map((t) => t.toFixed(0)).join(", ")} ms; GPU ${gpuTimes.map((t) => t.toFixed(0)).join(", ")} ms`)
  log(
    `TEXTURES at load ${(loadedBytes / 2 ** 20).toFixed(0)} MiB, now ${(engine.gpu.bytes / 2 ** 20).toFixed(0)} MiB, peak ${(peakBytes / 2 ** 20).toFixed(0)} MiB (sweeps and checks keep extra scratch)`
  )
  const out: Array<number> = []
  const t2 = performance.now()
  for (let i = 0; i < (params.length ? 64 : 48); i++) {
    if (token === tokenizer.specialTokens.eos) break
    out.push(token)
    engine.markSeen(token)
    token = await pick(await engine.forwardHidden([token]))
  }
  const decodeMs = performance.now() - t2
  log(`REPLY: ${JSON.stringify(tokenizer.decode(out))}`)
  {
    // Determinism: junk tokens, a reset, and the same reply again.
    for (let i = 0; i < 200; i++) await engine.forwardNoLogits([1000 + i])
    const again: Array<number> = []
    engine.reset()
    engine.setSeen(prompt, tokenizer.vocabSize)
    let t = await pick(await engine.forwardHidden(prompt))
    for (let i = 0; i < out.length; i++) {
      if (t === tokenizer.specialTokens.eos) break
      again.push(t)
      engine.markSeen(t)
      t = await pick(await engine.forwardHidden([t]))
    }
    const same = again.length === out.length && again.every((x, i) => x === out[i])
    log(
      same
        ? "RESET CHECK: same reply after junk and a reset"
        : `RESET CHECK: DIFFERENT after junk and a reset: ${JSON.stringify(tokenizer.decode(again))}`
    )
  }
  {
    // The bits of the prompt's logits and of 8 writing steps' (the reply's
    // tokens), hashed: the same hash on two builds or settings means the
    // same numbers, not just the same reply.
    engine.reset()
    let h = 0x811c9dc5
    const mix = (logits: Float32Array) => {
      const bytes = new Uint8Array(logits.buffer, logits.byteOffset, logits.byteLength)
      for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i], 0x01000193)
    }
    mix(await engine.forward(prompt))
    for (const t of out.slice(0, 8)) mix(await engine.forward([t]))
    log(`LOGITS HASH: ${(h >>> 0).toString(16)} (the prompt and ${Math.min(8, out.length)} writing steps)`)
  }
  // How speculative decoding with prompt lookup would fare on this reply:
  // at each step, draft up to 3 tokens by matching the history's last
  // 3, 2 or 1 tokens earlier in the history, and count how many of the
  // drafts the (greedy) reply actually continues with.
  {
    const history = [...prompt]
    let steps = 0
    let i = 0
    while (i < out.length) {
      const draft = lookupDraft([...history, out[i]], 7)
      let accepted = 0
      while (accepted < draft.length && out[i + 1 + accepted] === draft[accepted]) accepted++
      const kept = 1 + accepted
      history.push(...out.slice(i, i + kept))
      i += kept
      steps++
    }
    log(
      `SPECULATIVE (prompt lookup, 3 drafts): ${out.length} tokens in ${steps} verify steps, ${(out.length / steps).toFixed(2)} tokens per step`
    )
  }
  log(
    `prompt ${promptMs.toFixed(0)} ms (${((prompt.length / promptMs) * 1000).toFixed(1)} tokens/s), ${out.length} tokens in ${decodeMs.toFixed(0)} ms (${((out.length / decodeMs) * 1000).toFixed(1)} tokens/s)`
  )
  // The same reply with speculative decoding, as the worker writes:
  // drafts by prompt lookup checked in one batch, greedy, so the tokens
  // must match the plain loop's exactly.
  // The worker's policy (src/handler.ts: DRAFT_MATCH, DRAFTS).
  for (const [minMatch, maxDrafts] of [[2, 7]]) {
    engine.reset()
    engine.setSeen(prompt, tokenizer.vocabSize)
    let tok = await pick(await engine.forwardHidden(prompt))
    const history = [...prompt]
    const spec: Array<number> = []
    let steps = 0
    const t3 = performance.now()
    const limit = params.length ? 64 : 48
    while (spec.length < limit && tok !== tokenizer.specialTokens.eos) {
      spec.push(tok)
      engine.markSeen(tok)
      history.push(tok)
      if (spec.length >= limit) break
      const drafts = lookupDraft(
        history,
        Math.min(maxDrafts, limit - spec.length - 1),
        minMatch
      )
      const batch = [tok, ...drafts]
      await engine.forwardHidden(batch, { draft: drafts.length > 0 })
      steps++
      let kept = 1
      let next = -1
      for (let i = 0; i < batch.length; i++) {
        const choice = await pick(i)
        if (i + 1 < batch.length && choice === batch[i + 1] && batch[i + 1] !== tokenizer.specialTokens.eos) {
          kept++
          spec.push(choice)
          engine.markSeen(choice)
          history.push(choice)
          continue
        }
        next = choice
        break
      }
      if (drafts.length) engine.accept(kept)
      if (next < 0) break
      tok = next
    }
    const specMs = performance.now() - t3
    const same = spec.length === out.length && spec.every((t, i) => t === out[i])
    const firstDiff = spec.findIndex((t, i) => t !== out[i])
    log(
      `SPECULATIVE match ${minMatch}+, ${maxDrafts} drafts: ${spec.length} tokens in ${steps} steps, ${specMs.toFixed(0)} ms (${((spec.length / specMs) * 1000).toFixed(1)} tokens/s); ${same ? "same tokens as plain decoding" : `DIFFERENT from plain decoding at token ${firstDiff}`}`
    )
  }
}

onmessage = ({ data }) => {
  // ?tune=knob:value,knob:value sets TUNING before anything runs.
  for (const pair of ((data as { tune?: string }).tune ?? "").split(",")) {
    const [knob, value] = pair.split(":")
    if (knob && value !== undefined)
      (TUNING as Record<string, number>)[knob] = Number(value)
  }
  ;(data.smoke ? smoke(data) : run(data)).then(
    () => postMessage({ type: "done" }),
    (error: unknown) =>
      postMessage({
        type: "error",
        message:
          error instanceof Error
            ? `${error.message}\n${error.stack}`
            : String(error)
      })
  )
}
