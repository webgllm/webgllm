// The worker's generate function on a scripted engine: finish reasons, stop
// sequences, tool calls held to their tools and seeded sampling, end to end through the
// real decode loop (as worker-cancellation.test.ts extracts it).
import assert from "node:assert/strict"
import { after, test } from "node:test"
import { mkdtemp, readFile, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { pathToFileURL } from "node:url"
import { createRequire } from "node:module"
import type { WorkerRequest, WorkerResponse } from "./protocol.js"
import type { Constraint } from "./constraint/index.js"
import { PrefixStore } from "./prefix-store.js"
import { createThinkingSplitter, createThinkingTracker, splitThinking } from "./reply.js"
import { loadTokenizer } from "./tokenizer.js"
import { createReplyReader, planCompletion } from "./chat-completions.js"
import { LFM3_BUDGET_MESSAGE } from "./model-meta.js"
import { resolveSampling } from "./model-sampling.js"
import { seededUniforms } from "./seeded-random.js"

const require = createRequire(join(process.cwd(), "package.json"))
const { build } = await import(pathToFileURL(require.resolve("esbuild")).href) as typeof import("esbuild")
const temporary = await mkdtemp(join(tmpdir(), "webgl-worker-generation-"))
after(() => rm(temporary, { recursive: true, force: true }))
const source = await readFile(join(process.cwd(), "src/handler.ts"), "utf8")
const start = source.indexOf("async function generate(request: GenerateRequest)")
const forwardStart = source.indexOf("\n/**\n * WebLLM's forwardTokensAndSample: reads `inputIds`", start)
const end = source.indexOf("\n/**\n * Generations run one after another", start)
assert.ok(start >= 0 && forwardStart > start && end > forwardStart)
const outfile = join(temporary, "generate.mjs")
await build({ stdin: { loader: "ts", resolveDir: join(process.cwd(), "src"), contents: `
  import { adaptivePrefixFor } from './checkpoint-policy.js';
  import { modelMeta } from './model-meta.js';
  import { anchorFor, readPrompt, systemPrefixFor, templateFramingFor } from './prompt.js';
  import { createThinkingBudget as createThinkingBudgetOf, generationPromptTokens, openClosers } from './thinking-budget.js';
  import { outputTokenLimit } from './generation-limits.js';
  import { StructuredGeneration, maskLogits } from './structured-generation.js';
  import { tokenAllowed } from './constraint/index.js';
  import { withPromptCachePolicy } from './prompt-cache-policy.js';
  import { PrefixStore, savePromptPrefix } from './prefix-store.js';
  import { persistPrefix, untilAborted } from './prefix-disk.js';
  import { planToolChoice } from './tool-choice.js';
  import { withSpaceBeforeCalls } from './tool-calls.js';
  import { callVocab, ToolCallGrammar } from './tool-call-grammar.js';
  import { createStopFilter } from './stop-sequences.js';
  import { DEFAULT_REPEAT_LAST_N, PenaltyWindow } from './penalty-window.js';
  import { seededUniforms } from './seeded-random.js';
  import { CodedError } from './worker-errors.js';
  import { createSampler, draw, drawAt, grammarMixture, logprobsOf, verify, verifyAt } from './sampler.js';
  import { resolveSampling } from './model-sampling.js';
  import { DraftPolicy, GuessPolicy, draftTimes, lookupDraft } from './draft.js';
  import { closesWithText, createThinkingSplitter, createThinkingTracker, opensWithText, placeTokens, textOf, THINK_OPEN, thoughtTokens } from './reply.js';
  import { createReplyReader, readsToolCalls } from './chat-completions.js';
  const MAX_CHUNKS = 64, TUNING = { draftMatch: 2, draftStart: 4, guessDrafts: 0 };
  const DRAFTS = 7;
  // (Text prompts: the image steps pass the prompt through; image-input.test.ts covers them.)
  const promptImages = async (_model, prompt) => ({ prompt, keys: prompt, images: [] }), encodeImages = async () => 0;
  const abortFor = () => new AbortController().signal;
  const writeGpuNote = () => undefined;
  export function makeGenerate(state) {
    const stopped = state.stopped, post = m => state.messages.push(m), logitProcessors = state.processors;
    const claimMemory = (model, bytes) => void state.claims?.push(bytes);
    const RECLAIM_BYTES = state.reclaimBytes ?? Infinity;
    let current = state.model;
    const draftCosts = state.draftCosts ?? new WeakMap();
    const startLoad = async () => state.model, createConstraint = async () => state.constraint();
    const requestedContext = (request) => request.contextLength;
    // (Each token the budget takes in, and its state after it: see budgetSteps.)
    const createThinkingBudget = (...args) => {
      const budget = createThinkingBudgetOf(...args);
      if (budget) for (const name of ["observe"]) {
        const of = budget[name].bind(budget);
        budget[name] = (token, ...rest) => { of(token, ...rest); state.budgetSteps.push({ token, state: budget.state }) };
      }
      return budget;
    };
    ${source.slice(start, end)}
    generate.forward = forwardTokens;
    generate.reset = resetChat;
    return generate;
  }
` }, outfile, bundle: true, format: "esm", platform: "node", conditions: ["webgllm/source"], logLevel: "error" })
const { makeGenerate } = await import(pathToFileURL(outfile).href)

/** Token ids 0–9 are control tokens; the rest are words of TEXT. */
const EOS = 1, END_OF_TEXT = 7, THINK = 3, THINK_END = 4, TOOL_CALL = 5, TOOL_CALL_END = 6
const TEXT: Record<number, string> = { [THINK]: "<think>", [THINK_END]: "</think>", [TOOL_CALL]: "<tool_call>", [TOOL_CALL_END]: "</tool_call>" }
// Tokens that are bytes, not whole characters (a character's first bytes, the rest of one): their bytes.
const BYTES: Record<number, Uint8Array> = {}
const words = ["Hello", " world", ".", " STOP", " more", "{", "\"city\"", ":", "\"Oslo\"", "}", " hm", "\n\n", "a", "b", "c", "d", "<thi", "nk>", "</thi",
  "\n<function=get_weather>\n", "<parameter=city>\n", "Oslo", "\n</parameter>\n", "</function>\n", "nk>{", "<tool_c", "all>", "\"", "<", "thi", "</", "think", ">", ">The", "The", "/", "hink>", "ink>", "k>", "```", "\n"]
words.forEach((w, i) => { TEXT[10 + i] = w })
const id = (w: string) => 10 + words.indexOf(w)
const GENERATION = "\u0000generation prompt"

/**
 * A model whose greedy picks follow `script` (then EOS), and whose sampled
 * candidates are `candidates` (ids and logits) at every step.
 */
function scripted(script: number[], options: { ranked?: Array<number[]>; drafting?: boolean; prompt?: number[]; candidates?: [number[], number[]]; constraint?: () => Constraint; contextLength?: number; forwardLogits?: () => Float32Array; growBy?: number; processors?: Map<string, { processLogits: (logits: Float32Array) => Float32Array; processSampledToken: (token: number) => void; resetState: () => void }> } = {}) {
  const queue = script.slice()
  const stopped = new Set<string>(), messages: WorkerResponse[] = []
  const masks: Array<Uint32Array | null> = []
  // The mask in force at each pick.
  const stepMasks: Array<Uint32Array | null> = []
  let current: Uint32Array | null = null
  // Tokens refused until the next setSeen (Engine.refuse: in every selection, masked or not).
  const refused = new Set<number>()
  const drawable = (t: number) => allows(current, t) && !refused.has(t)
  // What the penalties were given: the tokens set as seen, and each pick's penalties.
  const seen: number[][] = [], penalties: Array<[number, number]> = []
  let position = 0
  // Whole-logit readbacks, and raw prompts tokenized.
  const reads = { batches: [] as number[][], penaltyRows: [] as number[], logits: 0, raw: [] as string[], forwards: [] as number[], unmaskedToo: [] as boolean[] }
  const claims: number[] = []
  // With `ranked`, the model's picks by the reply's position, each the first its mask allows (what argmax over
  // masked logits does): row r of a batch starting at reply token i picks for position i + r + 1.
  let promptEnd = -1
  let batchStart = -1
  const rankedPick = (index: number) => {
    const ranking = options.ranked![index] ?? [EOS]
    return ranking.find(drawable) ?? ranking[0]!
  }
  // The ranking after row `row` of the last batch (the prompt's first), for logits and candidates read back.
  const rankingAt = (row: number) => options.ranked![batchStart < 0 ? 0 : batchStart - promptEnd + row + 1] ?? [EOS]
  // Sampled candidates by the ranking: 20 apart in logits, so the first one drawable is drawn whatever the seed.
  const rankedCandidates = (row: number): [number[], number[]] => {
    const ranking = rankingAt(row)
    const rest = Array.from({ length: 64 }, (_, t) => t).filter((t) => !ranking.includes(t))
    return [[...ranking, ...rest], [...ranking.map((_, k) => 40 - 20 * k), ...rest.map(() => -40)]]
  }
  const engine = {
    contextLength: options.contextLength ?? 8192, snapshotLimit: 2, canSaveInside: false, canDraft: !!options.drafting, draftsReady: true, draftsCompiling: false,
    prepareDraftBatches: async () => undefined, guessing: false, guessedToken: -1,
    get position() { return position },
    // Token forwards (forwardTokensAndSample): the cache grows by `growBy` bytes each.
    async forward(ids: number[]) {
      position += ids.length
      reads.forwards.push(ids.length)
      engine.gpu.bytes += options.growBy ?? 0
      return options.forwardLogits?.() ?? new Float32Array(64)
    },
    gpu: { compiled: { count: 0, times: new Map() }, bytes: 0, presentationAdvice: { relaxation: true }, validatedPresentation: undefined,
      calibratePromptPacing: () => undefined },
    tuned: { submissionOverlap: 0 },
    setAllowedTokens(mask: Uint32Array | null) { masks.push(mask); current = mask },
    // (An answer's rows each have their mask: the first row's is the one a token drawn alone is held to.)
    setAllowedTokenRows(rows: readonly Uint32Array[]) { masks.push(rows[0] ?? null); current = rows[0] ?? null },
    dropGuess() {}, keepGuess() {}, accept(kept: number) { if (batchStart >= 0) position = batchStart + kept }, reset() {}, canResume() { return false },
    rewind() { position = 0; return 0 }, rewindPosition() { return 0 }, snapshotPosition() { return undefined }, snapshot() { return undefined },
    batchSizes(count: number) { return [count] },
    preparePrompt: async () => undefined,
    setImages() {},
    // The first forward is the prompt's (in one batch: see batchSizes); the ones after it the reply's.
    async forwardHidden(batch: number[]) {
      if (promptEnd >= 0 && batch.length > 1) reads.batches.push(batch.slice())
      if (promptEnd >= 0) batchStart = position
      position += batch.length
      if (promptEnd < 0) promptEnd = position
      return batch.length - 1
    },
    setSeen(tokens: Iterable<number>) { seen.push([...tokens]); refused.clear() }, markSeen() {}, setSeenState() {},
    refuse(token: number) { refused.add(token) },
    async argmax(_row: number, _rows: number, penalty: number, _seenRows: unknown[], _guess: boolean, presence = 0) {
      penalties.push([penalty, presence])
      if (_rows > 1) reads.penaltyRows.push(_seenRows.length)
      stepMasks.push(current)
      if (options.ranked) {
        const first = batchStart < 0 ? 0 : batchStart - promptEnd + _row + 1
        return Int32Array.from({ length: _rows }, (_, r) => rankedPick(first + r))
      }
      const scriptedToken = queue.shift()
      const token = scriptedToken ?? EOS
      // A model draws only what its mask allows: a script that goes past it is a wrong test. (Past its end, the
      // end of the reply is only what's left to draw.)
      if (scriptedToken !== undefined) assert.ok(drawable(token), `the mask refuses the scripted ${JSON.stringify(TEXT[token] ?? token)} at pick ${stepMasks.length - 1}`)
      return Int32Array.of(token)
    },
    // Every logit read back: the scripted token at 4, the one after it in the script at 2, the rest at 0.
    // (With `ranked`, the position's ranking from 40 down by 20s, the rest at -40.)
    async logits(row = 0) {
      const logits = new Float32Array(64)
      if (options.ranked) {
        logits.fill(-40)
        rankingAt(row).forEach((t, k) => { logits[t] = 40 - 20 * k })
        reads.logits++
        return logits
      }
      if (queue.length > 1) logits[queue[1]] = 2
      logits[queue.shift() ?? EOS] = 4
      reads.logits++
      return logits
    },
    // The candidates with the mask in force (refused ones at -Infinity), and without it when asked for too.
    async candidates(_row = 0, _k = 0, _penalty = 1, _guess = false, _presence = 0, unmaskedToo = false, _guessFraction?: number) {
      const [ids, logits] = options.candidates ?? rankedCandidates(_row)
      const raw = { ids: Int32Array.from(ids), logits: Float32Array.from(logits) }
      reads.unmaskedToo.push(unmaskedToo)
      const masked = { ids: raw.ids, logits: raw.logits.map((l, i) => drawable(ids[i]!) ? l : -Infinity) }
      const unmasked = { ids: raw.ids, logits: raw.logits.map((l, i) => refused.has(ids[i]!) ? -Infinity : l) }
      return unmaskedToo && current ? { ...masked, unmasked } : masked
    },
    async pick(_row: number, rows: number, _k = 0, _penalty = 1, _seen: unknown[] = [], _guess = false, _row0 = 0, _presence = 0, unmaskedToo = false, _guessFraction?: number) {
      return Promise.all(Array.from({ length: rows }, (_, r) => this.candidates(r, 0, 1, false, 0, unmaskedToo)))
    }
  }
  const tokenizer = {
    encodeChat: () => options.prompt ?? [2, 20, 21, 22, 23, 24],
    // The template's generation prompt (see generationPromptTokens): the prompt's last turn, from its <|im_start|>.
    applyChatTemplate: (_chat: unknown, o: { addGenerationPrompt?: boolean; continueFinalMessage?: boolean }) => o.addGenerationPrompt || o.continueFinalMessage ? GENERATION : "",
    encode: (prompt: string) => {
      if (prompt === GENERATION) { const all = options.prompt ?? [2, 20, 21, 22, 23, 24]; return all.slice(all.lastIndexOf(2)) }
      reads.raw.push(prompt)
      return prompt === "" ? [] : prompt.endsWith("<think>") ? [2, 20, THINK] : [2, 20, 21]
    },
    vocabSize: 64,
    specialTokens: { think: THINK, thinkEnd: THINK_END, eos: EOS, imStart: 2, toolCall: TOOL_CALL, toolCallEnd: TOOL_CALL_END },
    endOfGeneration: new Set([EOS, END_OF_TEXT]),
    isEndOfGeneration: (t: number) => t === EOS || t === END_OF_TEXT,
    writesParallelToolCalls: () => true,
    isSpecial: (t: number) => t < 10,
    // The chat format's preserved tokens: its think tags and call markers.
    preservedTokens: new Set([THINK, THINK_END, TOOL_CALL, TOOL_CALL_END]),
    tokenToId: (token: string) => Object.entries(TEXT).find(([, text]) => text === token)?.[0] as number | undefined,
    constraintTokenizer: {},
    decode: (ids: ArrayLike<number>) => Array.from(ids, (t) => TEXT[t] ?? "").join(""),
    tokenBytes: (t: number) => BYTES[t] ?? new TextEncoder().encode(TEXT[t] ?? ""),
    // (The special tokens' text, with the flag llama.cpp's tokens carry: the XML format's tags are those alone. A
    // character's bytes in several tokens are its text once the last of them comes.)
    createStreamDecoder: () => {
      let held = new Uint8Array(0)
      const pushPiece = (t: number): { text: string; special?: string } => {
        // (A special token after a character's first bytes shows them as they are, "\uFFFD", then its text.)
        if (t < 10 && TEXT[t]) {
          const before = new TextDecoder().decode(held)
          held = new Uint8Array(0)
          return { text: before + TEXT[t]!, special: TEXT[t]! }
        }
        const bytes = Uint8Array.from([...held, ...(BYTES[t] ?? new TextEncoder().encode(TEXT[t] ?? ""))])
        try {
          const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes)
          held = new Uint8Array(0)
          return { text }
        } catch {
          held = bytes
          return { text: "" }
        }
      }
      const flush = () => {
        const text = new TextDecoder().decode(held)
        held = new Uint8Array(0)
        return text
      }
      return { push: (t: number) => pushPiece(t).text, pushPiece, flush }
    }
  }
  const model = { model: "LiquidAI/LFM3-1.7B-GGUF", engine, tokenizer, cached: [] as number[], claimed: 0, prefixes: new PrefixStore(() => {}) }
  // Batches priced as cheap beside a token alone, so drafts are checked as soon as they're found.
  const draftCosts = new WeakMap([[engine, { single: 1000, batch: [null, ...Array(7).fill(1)], samples: 5 }]])
  // (The budget's state after each token it took in.)
  const budgetSteps: Array<{ token: number; state: string }> = []
  const state = { draftCosts, stopped, messages, model, constraint: options.constraint, processors: options.processors, claims, reclaimBytes: options.growBy === undefined ? undefined : 32 * 2 ** 20, budgetSteps }
  const generate = makeGenerate(state) as ((r: Request) => Promise<void>) & { forward: (r: Forward) => Promise<void>; reset: (r: Extract<WorkerRequest, { type: "reset" }>) => void }
  return { generate, messages, masks, stepMasks, seen, penalties, reads, claims, model, refused, stopped, budgetSteps }
}

type Request = Extract<WorkerRequest, { type: "generate" }>
type Forward = Extract<WorkerRequest, { type: "forward" }>
const forward = (inputIds: number[], sampling: Partial<Forward["sampling"]> = {}): Forward => ({
  type: "forward", id: "f", model: "LiquidAI/LFM3-1.7B-GGUF", inputIds, sampling: { temperature: 0, top_k: 0, repetition_penalty: 1, ...sampling }
})
const forwarded = (messages: WorkerResponse[]) => messages.flatMap((m) => (m.type === "forwarded" ? [m.token] : []))
const request = (extra: Partial<Request> = {}): Request => ({
  type: "generate", id: "r", model: "LiquidAI/LFM3-1.7B-GGUF", chat: [{ role: "user", content: "Hi" }], tools: [], thinking: false,
  sampling: { temperature: 0, top_k: 1, repetition_penalty: 1 }, ...extra
})
const text = (messages: WorkerResponse[]) => messages.map((m) => m.type === "token" ? m.text : "").join("")
const done = (messages: WorkerResponse[]) => {
  const d = messages.find((m) => m.type === "done")
  assert.ok(d?.type === "done")
  return d
}

test("drafts resume after an edit and a wrong continuation still rolls back", async () => {
  const start = ["a", "b", "c", "d", "Hello"].map(id)
  const rest = [" world", ".", " more"].map(id)
  const prompt = [2, ...start, id(" STOP"), ...rest, 2, 20, 21]
  for (const continuation of [rest, [id(" hm"), id(".")]]) {
    const tokens = [...start, id("The"), ...continuation]
    const ranked = tokens.map(t => [t])
    for (const [repetition_penalty, presence_penalty] of [[1, 0], [1.1, 0], [1, 0.5]]) {
      const s = scripted([], { ranked, prompt, drafting: true })
      await s.generate(request({ sampling: { temperature: 0, top_k: 1, repetition_penalty, presence_penalty } }))
      assert.equal(text(s.messages), tokens.map(t => TEXT[t]).join(""))
      assert.ok(s.reads.batches.some(b => b[0] === id("The") && b[1] === rest[0]))
      const active = repetition_penalty !== 1 || presence_penalty !== 0
      assert.equal(s.reads.penaltyRows.some(n => n > 0), active)
    }
  }
})

test("any end-of-generation token ends the reply, not only the eos, and writes no text", async () => {
  const a = scripted([id("Hello"), END_OF_TEXT, id(" world")])
  await a.generate(request())
  assert.equal(text(a.messages), "Hello")
  assert.equal(done(a.messages).finishReason, "stop")
  assert.equal(done(a.messages).stats.outputTokens, 2)
})

test("a required call's mask refuses every end-of-generation token until the call is written", async () => {
  // (In its thinking, where the call's own grammar leaves the tokens free.)
  const a = scripted([id(" hm")], { prompt: [2, 20, THINK] })
  await a.generate(request({ thinking: true, maxTokens: 1, tools: [{ type: "function", function: { name: "f", parameters: { type: "object" } } }], toolChoice: "required" }))
  const first = a.stepMasks[0]
  assert.ok(first)
  assert.equal(allows(first, EOS), false)
  assert.equal(allows(first, END_OF_TEXT), false)
})

test("an end-of-turn token finishes with stop, maxTokens with length", async () => {
  const a = scripted([id("Hello"), id(" world")])
  await a.generate(request())
  assert.equal(text(a.messages), "Hello world")
  assert.equal(done(a.messages).finishReason, "stop")
  const b = scripted([id("Hello"), id(" world"), id(".")])
  await b.generate(request({ maxTokens: 2 }))
  assert.equal(text(b.messages), "Hello world")
  assert.equal(done(b.messages).finishReason, "length")
  // The end-of-turn token as the last allowed one is still a stop.
  const c = scripted([id("Hello")])
  await c.generate(request({ maxTokens: 2 }))
  assert.equal(done(c.messages).finishReason, "stop")
  const z = scripted([id("Hello")])
  await z.generate(request({ maxTokens: 0 }))
  assert.equal(done(z.messages).finishReason, "length")
})

test("a stop sequence ends the reply before it, and is never sent", async () => {
  const s = scripted([id("Hello"), id(" world"), id(" STOP"), id(" more")])
  await s.generate(request({ stop: [" ST"] }))
  assert.equal(text(s.messages), "Hello world")
  assert.equal(done(s.messages).finishReason, "stop")
  assert.equal(done(s.messages).stats.outputTokens, 3)
  // In the thinking too, as llama.cpp's server matches all the text.
  const t = scripted([THINK, id(" STOP"), THINK_END, id("\n\n"), id("Hello"), id(" STOP"), id(" more")])
  await t.generate(request({ stop: [" STOP"], thinking: true }))
  assert.equal(text(t.messages), "<think>")
  // A held-back partial match that doesn't complete is sent at the end.
  const u = scripted([id("Hello"), id(" STOP")])
  await u.generate(request({ stop: [" STOPPED"] }))
  assert.equal(text(u.messages), "Hello STOP")
})

test("greedy text is unchanged by a seed", async () => {
  const plain = scripted([id("a"), id("b"), id("c")])
  await plain.generate(request())
  const seeded = scripted([id("a"), id("b"), id("c")])
  await seeded.generate(request({ seed: 7 }))
  assert.equal(text(seeded.messages), text(plain.messages))
})

test("under a mask a token is drawn as llama.cpp draws it with a grammar: unmasked first, masked only for a refused token", async () => {
  // Unmasked, top-k 2 keeps the end (0.5) and a (0.3): 0.625 and 0.375. The end is refused (a required call isn't
  // written), so a gets 0.375 plus 0.625 times its masked share (top-k 2 of a 0.3, b 0.2: 0.6), 0.75 in all, and b 0.25.
  // Masking first would give a 0.6 and b 0.4.
  const a = id("a"), b = id("b")
  const candidates: [number[], number[]] = [[EOS, a, b], [Math.log(0.5), Math.log(0.3), Math.log(0.2)]]
  const sampling = { temperature: 1, top_k: 2, repetition_penalty: 1 }
  // A seed whose first draw falls between the two: a with llama.cpp's rule, b with the mask first.
  let seed = 0
  while (!(seededUniforms(seed)(0) > 0.62 && seededUniforms(seed)(0) < 0.73)) seed++
  const s = scripted([], { candidates, prompt: [2, 20, THINK] })
  await s.generate(request({ sampling, seed, maxTokens: 1, thinking: true, tools: [weather], toolChoice: "required" }))
  assert.equal(text(s.messages), "<think>a")
  assert.deepEqual(s.reads.unmaskedToo, [true])
})

test("a seed reproduces a sampled reply", async () => {
  const candidates: [number[], number[]] = [[id("a"), id("b"), id("c"), id("d")], [1, 1, 1, 1]]
  const sampling = { temperature: 1, top_k: 4, repetition_penalty: 1 }
  const run = async (seed?: number) => {
    const s = scripted([], { candidates })
    await s.generate(request({ sampling, seed, maxTokens: 24 }))
    return text(s.messages)
  }
  const first = await run(1234)
  assert.equal(first.length, 24)
  assert.equal(await run(1234), first)
  const others = new Set([await run(1), await run(2), await run(3)])
  assert.ok(others.size > 1 || !others.has(first))
})

/** A constraint that takes any token and is complete once `last` is accepted. */
function jsonConstraint(last: number) {
  const accepted: number[] = []
  const constraint: Constraint = {
    vocabSize: 64, eosTokenId: EOS,
    get complete() { return accepted.includes(last) },
    // Any text and the end; no other control token (ids 2–9), as a schema allows none.
    computeMask: () => Uint32Array.of(0xffffffff & ~0x3fc, 0xffffffff),
    accept: (t) => { accepted.push(t) },
    clone: () => constraint,
    dispose: () => {}
  }
  return { constraint, accepted }
}

const weather = { type: "function" as const, function: { name: "get_weather", parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } } }
const json = [id("{"), id("\"city\""), id(":"), id("\"Oslo\""), id("}")]

/** A whole call to get_weather, in LFM3's format. */
const CALL = [TOOL_CALL, id("\n<function=get_weather>\n"), id("<parameter=city>\n"), id("Oslo"), id("\n</parameter>\n"), id("</function>\n"), TOOL_CALL_END]
const callText = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
const blocksEnd = (mask: Uint32Array | null) => !!mask && (mask[EOS >>> 5] & (1 << (EOS & 31))) === 0
const allows = (mask: Uint32Array | null, token: number) => !mask || (mask[token >>> 5] & (1 << (token & 31))) !== 0

test("offering tools only indexes the vocabulary when a call needs it", async (t) => {
  for (const call of [false, true]) {
    const s = scripted(call ? CALL : [id("Hello")])
    const bytes = t.mock.method(s.model.tokenizer, "tokenBytes")
    await s.generate(request({ tools: [weather] }))
    assert.equal(text(s.messages), call ? callText : "Hello")
    // " more" is in the vocabulary, never in either reply.
    assert.equal(bytes.mock.calls.some(({ arguments: [token] }) => token === id(" more")), call)
  }
})

test("a named tool's call is written in the model's format, held to that tool, and read from the text", async () => {
  const s = scripted([...CALL])
  await s.generate(request({ tools: [weather], toolChoice: { name: "get_weather" } }))
  assert.equal(text(s.messages), callText)
  assert.equal(done(s.messages).finishReason, "stop")
  // Each step's mask allowed the token the script drew, and the end only once the call was closed.
  CALL.forEach((token, i) => assert.ok(allows(s.stepMasks[i + 1] ?? null, CALL[i + 1] ?? EOS) || i === CALL.length - 1, `step ${i}`))
  assert.deepEqual(s.stepMasks.map(blocksEnd), [...Array(CALL.length).fill(true), false])
})

test("an automatic call is held to its tools once its opening marker is written, and nothing before it", async () => {
  const s = scripted([id("Hello"), ...CALL])
  await s.generate(request({ tools: [weather] }))
  assert.equal(text(s.messages), "Hello" + callText)
  // Before the call, any word (thinking is off: only its markers are refused); inside it, only the call's.
  assert.ok(allows(s.stepMasks[0]!, id("a")) && allows(s.stepMasks[1]!, id("a")))
  assert.ok(!allows(s.stepMasks[2]!, id("a")))
  assert.ok(allows(s.stepMasks[2]!, id("\n<function=get_weather>\n")))
})

test("required: a short line may come before the call (llama.cpp PR #33877), no `<` or second line, and no end before it's closed", async () => {
  const s = scripted([...CALL])
  await s.generate(request({ tools: [weather], toolChoice: "required" }))
  assert.equal(text(s.messages), callText)
  assert.ok(allows(s.stepMasks[0]!, TOOL_CALL) && allows(s.stepMasks[0]!, id("Hello")))
  for (const token of [id("<thi"), TOOL_CALL_END, THINK, EOS]) assert.ok(!allows(s.stepMasks[0]!, token), TEXT[token] ?? String(token))
  // Every pick before the closing marker refused the end; the one after it allows it.
  assert.deepEqual(s.stepMasks.map(blocksEnd), [...Array(CALL.length).fill(true), false])
  const line = scripted([id("Hello"), ...CALL])
  await line.generate(request({ tools: [weather], toolChoice: "required" }))
  assert.equal(text(line.messages), "Hello" + callText)
})

test("required: a model that opens its own thought thinks first; a call written in the thinking ends it and is the call", async () => {
  // llama.cpp master's qwen3-coder handler: <tool_call> ends the reasoning and starts the call.
  const script = [THINK, id("a"), ...CALL]
  const thought = scripted(script)
  await thought.generate(request({ tools: [weather], toolChoice: "required", thinking: true }))
  assert.equal(text(thought.messages), "<think>a" + callText)
  // The first pick: the thought's opening marker, the call's, or the line before it (the thought is optional).
  assert.ok(allows(thought.stepMasks[0]!, THINK) && allows(thought.stepMasks[0]!, TOOL_CALL) && allows(thought.stepMasks[0]!, id("Hello")) && !allows(thought.stepMasks[0]!, TOOL_CALL_END))
  // Inside the call (after its marker), only the call's text.
  assert.ok(!allows(thought.stepMasks[3]!, id("Hello")) && allows(thought.stepMasks[3]!, id("\n<function=get_weather>\n")))
  const refused = thought.stepMasks.map(blocksEnd)
  assert.deepEqual(refused.slice(0, script.length), Array(script.length).fill(true))
  assert.equal(refused[script.length], false, "open once the call is closed")
})

test("required: a close written in ordinary tokens doesn't end the thought (llama.cpp's p.token); the </think> token does", async () => {
  // A reply the template opens in a thought: "</thi"+"nk>" is the thought's text; the call comes after the </think> token.
  const script = [id("a"), id("</thi"), id("nk>"), THINK_END, ...CALL]
  const s = scripted(script, { prompt: [2, 20, THINK] })
  await s.generate(request({ tools: [weather], toolChoice: "required", thinking: true }))
  assert.equal(text(s.messages), "<think>a</thi" + "nk></think>" + callText)
  // Still thinking after the text-written close: thinking is free.
  assert.ok(allows(s.stepMasks[3]!, id("<thi")))
  // After the token: a line of text or the call's opening marker.
  assert.ok(allows(s.stepMasks[4]!, id("Hello")) && allows(s.stepMasks[4]!, TOOL_CALL) && !allows(s.stepMasks[4]!, id("<thi")))
  const refused = s.stepMasks.map(blocksEnd)
  assert.deepEqual(refused.slice(0, script.length), Array(script.length).fill(true))
  assert.equal(refused[script.length], false)
})

test("required: a drafted </think> doesn't let the next token through on the thinking's mask", async () => {
  // The prompt holds "a b c d </think> <thi", so a thought of "a b c d" drafts "</think> <thi …" after it.
  const prompt = [2, 20, id("a"), id("b"), id("c"), id("d"), THINK_END, id("<thi"), 2, 20, THINK]
  // The model would rather write "<thi" after its thought than call; the required call's mask refuses `<` there, so it calls.
  const ranked = [[id("a")], [id("b")], [id("c")], [id("d")], [THINK_END], [id("<thi"), TOOL_CALL], ...CALL.slice(1).map((t) => [t])]
  for (const speculative of [false, true]) {
    const s = scripted([], { ranked, drafting: true, prompt })
    await s.generate(request({ tools: [weather], toolChoice: "required", thinking: true, speculative }))
    assert.equal(text(s.messages), "<think>abcd</think>" + callText, `speculative: ${speculative}`)
  }
})

test("a close written as text doesn't end a thinking budget: its </think> comes at the budget, as llama.cpp's", async () => {
  // "</thi"+"nk>" in ordinary tokens; the budget of 4 runs out at "Hello" and forces its close in place of " more".
  const ranked = [[id("a")], [id("</thi")], [id("nk>")], [id("Hello")], [id(" more")], [id(" world")]]
  for (const speculative of [false, true]) {
    const s = scripted([], { ranked, drafting: speculative, prompt: [2, 20, THINK] })
    await s.generate(request({ thinking: true, thinkingBudgetTokens: 4, speculative }))
    assert.equal(text(s.messages), "<think>a</thi" + "nk>Hello</think> world", `speculative: ${speculative}`)
    assert.equal(done(s.messages).stats.thinkingTokens, 4)
  }
})

test("a required call being written isn't cut into by a budget a close written as text didn't end", async () => {
  const script = [id("a"), id("</thi"), id("nk>"), ...CALL]
  for (const speculative of [false, true]) {
    const s = scripted(script, { prompt: [2, 20, THINK] })
    await s.generate(request({ tools: [weather], toolChoice: "required", thinking: true, thinkingBudgetTokens: 4, speculative }))
    assert.equal(text(s.messages), "<think>a</thi" + "nk>" + callText, `speculative: ${speculative}`)
    assert.equal(done(s.messages).finishReason, "stop")
  }
})

test("required with a thinking budget: a drafted token that spends the budget is followed by the budget's close, as without drafts", async () => {
  // The prompt holds "a b c d </thi nk> Hello", so a thought of "a b c d" drafts "</thi nk> Hello …"; the budget runs out at "</thi".
  const prompt = [2, 20, id("a"), id("b"), id("c"), id("d"), id("</thi"), id("nk>"), id("Hello"), 2, 20, THINK]
  // The budget's close (</think>) takes position 5; the call comes after it.
  const ranked = [[id("a")], [id("b")], [id("c")], [id("d")], [id("</thi")], [id("nk>")], ...CALL.map((t) => [t])]
  const texts: Array<string> = []
  for (const speculative of [false, true]) {
    const s = scripted([], { ranked, drafting: true, prompt })
    await s.generate(request({ tools: [weather], toolChoice: "required", thinking: true, thinkingBudgetTokens: 5, speculative }))
    texts.push(text(s.messages))
  }
  assert.equal(texts[0], "<think>abcd</thi</think>" + callText)
  assert.equal(texts[1], texts[0], "the same reply with drafts")
})

test("a structured answer starts at the </think> token, not at a close written in ordinary tokens, with a thinking budget or without", async () => {
  const schema = { type: "object", properties: { city: { type: "string" } }, required: ["city"] }
  for (const thinkingBudgetTokens of [undefined, 5])
    for (const speculative of [false, true]) {
      const j = jsonConstraint(id("}"))
      const s = scripted([id("a"), id("</thi"), id("nk>"), THINK_END, ...json], { constraint: () => j.constraint, prompt: [2, 20, THINK] })
      await s.generate(request({ outputSchema: schema, thinking: true, thinkingBudgetTokens, speculative }))
      const label = `budget ${thinkingBudgetTokens}, speculative ${speculative}`
      assert.equal(text(s.messages), "<think>a</thi" + "nk></think>" + "{\"city\":\"Oslo\"}", label)
      // The answer's tokens (and the end), and only those, went through its grammar.
      assert.deepEqual(j.accepted, [...json, EOS], label)
      assert.equal(done(s.messages).finishReason, "stop", label)
    }
})

test("a zero budget closes the empty thought at the reply's first token, with nothing written in it", async () => {
  for (const speculative of [false, true]) {
    const s = scripted([id("Hello"), id(" world")], { prompt: [2, 20, THINK] })
    await s.generate(request({ thinking: true, thinkingBudgetTokens: 0, speculative }))
    assert.equal(text(s.messages), "<think></think>Hello world", `speculative: ${speculative}`)
    assert.deepEqual(splitThinking(text(s.messages)), { thinking: "", answer: "Hello world" })
    assert.deepEqual(s.model.cached.slice(0, 4), [2, 20, THINK, THINK_END], "the prompt as the template wrote it, then the close")
    const stats = done(s.messages).stats
    assert.equal(stats.thinkingTokens, 0)
    assert.equal(stats.thinkingBudgetExhausted, true)
    // No mask after the close; `<think>` alone is refused, in every selection (Engine.refuse).
    assert.ok(allows(s.stepMasks[0]!, THINK) && allows(s.stepMasks[0]!, THINK_END))
    assert.deepEqual([...s.refused], [THINK])
  }
})

test("once a budget's thought has ended, <think> is refused for the rest of the reply (a deliberate deviation from llama.cpp, whose budget re-arms)", async () => {
  // Closed by the budget, or by the model: the model's next choice is written instead of a second thought.
  const thoughts: Array<[string, number[][]]> = [["budget's close", [[id("a")], [id("b")]]], ["model's close", [[id("a")], [THINK_END]]]]
  for (const [label, first] of thoughts) {
    const s = scripted([], { ranked: [...first, [id("Hello")], [THINK, id(" world")], [THINK, id(".")]], prompt: [2, 20, THINK] })
    await s.generate(request({ thinking: true, thinkingBudgetTokens: 1 }))
    assert.equal(text(s.messages), "<think>a</think>Hello world.", label)
    assert.equal(done(s.messages).stats.thinkingTokens, 1, label)
    assert.ok(s.refused.has(THINK), label)
  }
  // Before the thought ends, nothing is refused: the close comes at the budget as before.
  const open = scripted([], { ranked: [[id("a")], [id("b")]], prompt: [2, 20, THINK] })
  await open.generate(request({ thinking: true, thinkingBudgetTokens: 5 }))
  assert.equal(open.refused.size, 0)
})

test("Qwen3.5's generation prompt ends <think>\\n: the newline spends a token, and a zero budget forces </think> at once, as llama.cpp master's \"\\n</think>\" does", async () => {
  const NL = id("\n\n")
  const one = scripted([], { ranked: [[id("a")], [id("b")], [id("Hello")]], prompt: [2, 20, THINK, NL] })
  await one.generate(request({ thinking: true, thinkingBudgetTokens: 2 }))
  assert.equal(text(one.messages), "<think>a</think>Hello")
  const zero = scripted([], { ranked: [[id("a")], [id("Hello")]], prompt: [2, 20, THINK, NL] })
  await zero.generate(request({ thinking: true, thinkingBudgetTokens: 0 }))
  assert.equal(text(zero.messages), "<think></think>Hello")
})

test("with thinking off, a thought the model opens itself never reaches the reply, whatever budget the request names (a deliberate deviation from llama.cpp)", async () => {
  // LFM3 with thinking off: its template ends <think></think>, and it sometimes writes a <think> of its own.
  // llama.cpp master runs no budget for it (none is asked for) and reads that thought into the answer. Here thinking
  // off is a budget of 0, and the prompt's <think></think> has ended that budget's thought: <think> is refused at once.
  for (const thinkingBudgetTokens of [undefined, 1, 64])
    for (const speculative of [false, true]) {
      const label = `budget ${thinkingBudgetTokens}, speculative ${speculative}`
      const s = scripted([], { ranked: [[THINK, id("Hello")], [id(" world")], [THINK, EOS]], prompt: [2, 20, THINK, THINK_END], drafting: speculative })
      await s.generate(request({ thinking: false, speculative, ...(thinkingBudgetTokens !== undefined && { thinkingBudgetTokens }) }))
      assert.equal(text(s.messages), "Hello world", label)
      const { stats } = done(s.messages)
      assert.equal(stats.thinkingTokens, 0, label)
      assert.equal(stats.thinkingBudgetTokens, 0, label)
      assert.equal(stats.thinkingBudgetExhausted, false, label)
    }
  // A template that leaves the thought out with thinking off: the model's own <think> is closed at once (the budget
  // of 0), and a <think> after that is refused.
  for (const speculative of [false, true]) {
    const s = scripted([], { ranked: [[THINK], [id("a")], [THINK, id("Hello")], [id(" world")]], prompt: [2, 20, 21], drafting: speculative })
    await s.generate(request({ thinking: false, speculative }))
    assert.equal(text(s.messages), "<think></think>Hello world", `speculative ${speculative}`)
    assert.equal(done(s.messages).stats.thinkingBudgetExhausted, true)
  }
  // A reply that opens no thought is as the model writes it.
  const plain = scripted([id("Hello"), id(" world")], { prompt: [2, 20, THINK, THINK_END] })
  await plain.generate(request({ thinking: false }))
  assert.equal(text(plain.messages), "Hello world")
  // Thinking unset (the template's default) or on, with no budget, thoughts run as the model writes them,
  // a second one too, as llama.cpp's: nothing is refused.
  for (const thinking of [undefined, true]) {
    const s = scripted([THINK, id("a"), THINK_END, id("Hello"), THINK, id("b"), THINK_END], { prompt: [2, 20, THINK, THINK_END] })
    await s.generate(request({ thinking }))
    assert.equal(text(s.messages), "<think>a</think>Hello<think>b</think>", `thinking ${thinking}`)
    assert.equal(s.refused.size, 0)
  }
})

test("a zero budget with a required call: the call comes right after the close", async () => {
  for (const speculative of [false, true]) {
    const s = scripted(CALL, { prompt: [2, 20, THINK] })
    await s.generate(request({ tools: [weather], toolChoice: "required", thinking: true, thinkingBudgetTokens: 0, speculative }))
    assert.equal(text(s.messages), "<think></think>" + callText, `speculative: ${speculative}`)
  }
})

test("a zero budget with a structured answer: the answer starts right after the close", async () => {
  const schema = { type: "object", properties: { city: { type: "string" } }, required: ["city"] }
  const j = jsonConstraint(id("}"))
  const s = scripted(json, { constraint: () => j.constraint, prompt: [2, 20, THINK] })
  await s.generate(request({ outputSchema: schema, thinking: true, thinkingBudgetTokens: 0 }))
  assert.equal(text(s.messages), "<think></think>{\"city\":\"Oslo\"}")
  assert.deepEqual(j.accepted, [...json, EOS])
})

test("a zero budget near the end of the context still answers", async () => {
  const s = scripted([id("Hello")], { prompt: [2, 20, THINK], contextLength: 7 })
  await s.generate(request({ thinking: true, thinkingBudgetTokens: 0 }))
  assert.equal(splitThinking(text(s.messages)).answer, "Hello")
  assert.equal(done(s.messages).finishReason, "stop")
  assert.deepEqual(s.model.cached.slice(0, 4), [2, 20, THINK, THINK_END])
})

test("a zero budget's reply that spells <think> in ordinary tokens is answer text, not a thought", async () => {
  const s = scripted([id("<thi"), id("nk>"), id(" hm")], { prompt: [2, 20, THINK] })
  await s.generate(request({ thinking: true, thinkingBudgetTokens: 0 }))
  const reply = splitThinking(text(s.messages))
  assert.equal(reply.thinking, "")
  assert.equal(reply.answer, "<think> hm")
  assert.equal(done(s.messages).stats.thinkingTokens, 0)
})

test("a thinking budget above zero leaves the prompt as the template wrote it", async () => {
  const s = scripted([THINK_END, id("Hello")], { prompt: [2, 20, THINK] })
  await s.generate(request({ thinking: true, thinkingBudgetTokens: 4 }))
  assert.deepEqual(s.model.cached.slice(0, 4), [2, 20, THINK, THINK_END], "the reply's </think> follows the prompt's <think>")
  assert.equal(text(s.messages), "<think></think>Hello")
})

test("a structured answer's reasoning may write `</think>` in ordinary tokens, answer text after it too: it's the thought's", async () => {
  const schema = { type: "object", properties: { city: { type: "string" } }, required: ["city"] }
  const j = jsonConstraint(id("}"))
  const s = scripted([id("a"), id("</thi"), id("nk>{"), THINK_END, ...json], { constraint: () => j.constraint, prompt: [2, 20, THINK] })
  await s.generate(request({ outputSchema: schema, thinking: true }))
  assert.ok(allows(s.stepMasks[2]!, id("nk>{")))
  assert.equal(text(s.messages), "<think>a</thi" + "nk>{</think>" + "{\"city\":\"Oslo\"}")
  assert.deepEqual(j.accepted, [...json, EOS])
})

test("an output schema with a required or named call is refused", async () => {
  for (const toolChoice of ["required", { name: "get_weather" }] as const) {
    const s = scripted([])
    await assert.rejects(s.generate(request({ tools: [weather], toolChoice, outputSchema: { type: "object" } })), /can't be combined/)
  }
})

test("toolChoice naming an unknown tool fails", async () => {
  const s = scripted([])
  await assert.rejects(s.generate(request({ tools: [weather], toolChoice: { name: "nope" } })), /nope/)
})

test("a session too long for the model fails with context-length-exceeded", async () => {
  const s = scripted([], { contextLength: 6 })
  await assert.rejects(s.generate(request()), (error: unknown) =>
    // (The extracted bundle has its own CodedError class: read the code.)
    (error as { code?: string }).code === "context-length-exceeded")
})

test("stop sequences apply inside a structured answer too, as llama.cpp's server applies them", async () => {
  const schema = { type: "object", properties: { city: { type: "string" } }, required: ["city"] }
  const j = jsonConstraint(id("}"))
  const s = scripted([...json], { constraint: () => j.constraint })
  await s.generate(request({ outputSchema: schema, stop: ["\"Oslo\""] }))
  assert.equal(text(s.messages), "{\"city\":")
  assert.equal(done(s.messages).finishReason, "stop")
})

test("the repetition penalty counts the prompt's last tokens, as llama.cpp does", async () => {
  const s = scripted([id("Oslo")])
  await s.generate(request({ sampling: { temperature: 0, top_k: 1, repetition_penalty: 1.1 } }))
  assert.equal(s.seen.length, 1)
  assert.ok(s.seen[0].length > 0, "the prompt's tokens are penalized")
})

test("the penalties apply inside a constrained answer too, as llama.cpp's do", async () => {
  const schema = { type: "object", properties: { city: { type: "string" } }, required: ["city"] }
  const j = jsonConstraint(id("}"))
  const s = scripted([id(" hm"), THINK_END, ...json], { constraint: () => j.constraint })
  await s.generate(request({ outputSchema: schema, thinking: true, sampling: { temperature: 0, top_k: 1, repetition_penalty: 1.1, presence_penalty: 1.5 } }))
  assert.equal(text(s.messages), "<think> hm</think>{\"city\":\"Oslo\"}")
  // Thinking and the answer alike: the request's penalties (the grammar keeps the JSON valid).
  assert.deepEqual(new Set(s.penalties.map(String)), new Set(["1.1,1.5"]))
})

test("the request's sampling goes over the model's own, which goes over llama.cpp's defaults", async () => {
  const s = scripted([id("Oslo")])
  // As the load leaves it: the model's own config (a GGUF's general.sampling.* keys) over llama.cpp's defaults.
  Object.assign(s.model, { sampling: resolveSampling({ repetition_penalty: 1.3, presence_penalty: 0.5 }) })
  await s.generate(request({ sampling: { temperature: 0, top_k: 1, presence_penalty: 1.5 } }))
  assert.deepEqual(new Set(s.penalties.map(String)), new Set(["1.3,1.5"]))
  // Neither sets them: llama.cpp's repetition penalty (1, off) and presence penalty (0).
  const d = scripted([id("Oslo")])
  await d.generate(request({ sampling: { temperature: 0, top_k: 1 } }))
  assert.deepEqual(new Set(d.penalties.map(String)), new Set(["1,0"]))
})

test("with thinking switched off, the reply may still write the thinking markers, as llama.cpp's may", async () => {
  // LFM3 sometimes reasons in its answer anyway and ends that with `</think>`; masking it out left it looping.
  const s = scripted([id("Hello"), THINK_END, id(" world")])
  await s.generate(request({ thinking: false }))
  assert.deepEqual(s.masks.filter((m) => m !== null), [])
  assert.equal(text(s.messages), "Hello</think> world")
})

test("the thinking's tokens are counted without a budget too, as the reply reader reads the thinking", async () => {
  // (Thinking off holds a thought to a budget of 0, which counts it: see above. Here thinking is unset, the template's default.)
  // A thought the reply opens itself at its start: one token of thinking.
  const off = scripted([THINK, id(" hm"), THINK_END, id("Hello")])
  await off.generate(request({ thinking: undefined }))
  assert.equal(done(off.messages).stats.thinkingTokens, 1)
  // Thinking on, no budget.
  const on = scripted([THINK, id(" hm"), id(" hm"), THINK_END, id("Hello")])
  await on.generate(request({ thinking: true }))
  assert.equal(done(on.messages).stats.thinkingTokens, 2)
  // A closing tag written as ordinary tokens is the thought's text (llama.cpp matches the </think> token): the thought goes on.
  const split = scripted([THINK, id("</thi"), id("nk>"), id("Hello")])
  await split.generate(request({ thinking: undefined }))
  assert.equal(done(split.messages).stats.thinkingTokens, 3)
  const splitOne = scripted([THINK, id(" hm"), id("</thi"), id("nk>"), THINK_END, id("Hello")])
  await splitOne.generate(request({ thinking: undefined }))
  assert.equal(done(splitOne.messages).stats.thinkingTokens, 3)
  // Text that only looked like the start of a close is thinking.
  const notClose = scripted([THINK, id("</thi"), id(" hm"), THINK_END, id("Hello")])
  await notClose.generate(request({ thinking: undefined }))
  assert.equal(done(notClose.messages).stats.thinkingTokens, 2)
  // A <think> after answer text is answer text: no thinking.
  const late = scripted([id("Hello"), THINK, id(" hm"), THINK_END])
  await late.generate(request({ thinking: undefined }))
  assert.equal(done(late.messages).stats.thinkingTokens, undefined)
})

const logprobs = (messages: WorkerResponse[]) =>
  messages.flatMap((m) => (m.type === "token" || m.type === "done") && m.logprobs ? m.logprobs : [])

test("logprobs: each written token's log probability, with its likeliest alternatives", async () => {
  const s = scripted([id("Hello"), id(" world")])
  await s.generate(request({ logprobs: true, topLogprobs: 2 }))
  assert.equal(text(s.messages), "Hello world")
  const scored = logprobs(s.messages)
  assert.deepEqual(scored.map((l) => l.token), ["Hello", " world"])
  // 64 logits: one at 4, one at 2 (the token scripted next), 62 at 0.
  const z = Math.log(Math.exp(4) + Math.exp(2) + 62)
  assert.ok(Math.abs(scored[0].logprob - (4 - z)) < 1e-5)
  assert.deepEqual(scored[0].top_logprobs.map((l) => l.token), ["Hello", " world"])
  assert.ok(Math.abs(scored[0].top_logprobs[1].logprob - (2 - z)) < 1e-5)
  assert.deepEqual(scored[0].bytes, [...new TextEncoder().encode("Hello")])
  // Without them, the GPU picks the token and no logits are read back.
  const plain = scripted([id("Hello"), id(" world")])
  await plain.generate(request())
  assert.equal(plain.reads.logits, 0)
  assert.deepEqual(logprobs(plain.messages), [])
})

test("logit_bias is added to its tokens' logits before sampling", async () => {
  const s = scripted([id("Hello"), id("Hello"), id("Hello")])
  await s.generate(request({ logitBias: { [id(" more")]: 100 }, maxTokens: 2 }))
  assert.equal(text(s.messages), " more more")
  const banned = scripted([id("Hello"), id(" world")])
  await banned.generate(request({ logitBias: { [id("Hello")]: -100 }, maxTokens: 1 }))
  assert.equal(text(banned.messages), " world")
})

test("a logit processor gets every logit before each token, and hears each token written", async () => {
  const sampled: number[] = []
  let calls = 0
  const processor = {
    processLogits: (logits: Float32Array) => {
      calls++
      // The second token is the processor's choice.
      if (calls === 2) logits[id(" more")] = 50
      return logits
    },
    processSampledToken: (token: number) => void sampled.push(token),
    resetState: () => undefined
  }
  const s = scripted([id("Hello"), id(" world")], { processors: new Map([["LiquidAI/LFM3-1.7B-GGUF", processor]]) })
  await s.generate(request({ maxTokens: 2 }))
  assert.equal(text(s.messages), "Hello more")
  assert.deepEqual(sampled, [id("Hello"), id(" more")])
  // Another model's processor isn't this model's.
  const other = scripted([id("Hello")], { processors: new Map([["another/model", processor]]) })
  await other.generate(request())
  assert.equal(other.reads.logits, 0)
})

test("a raw prompt is tokenized as it is, with no chat template", async () => {
  const s = scripted([id("Hello")])
  await s.generate(request({ chat: [], prompt: "Once upon a time" }))
  assert.deepEqual(s.reads.raw, ["Once upon a time"])
  assert.equal(text(s.messages), "Hello")
  assert.equal(done(s.messages).stats.inputTokens, 3)
})

test("token forwards claim the memory their cache growth takes", async () => {
  // 24 MiB a forward: past the 32 MiB threshold on the second, and again on the fourth.
  const s = scripted([], { growBy: 24 * 2 ** 20 })
  for (let i = 0; i < 4; i++) await s.generate.forward(forward([20 + i]))
  assert.deepEqual(s.claims, [48 * 2 ** 20, 96 * 2 ** 20])
  assert.equal(s.model.claimed, 96 * 2 ** 20)
  assert.equal(forwarded(s.messages).length, 4)
})

test("a prefill (max_tokens: 0) claims the memory its prompt took, a saved prefix's included", async () => {
  const s = scripted([], { growBy: 0 })
  // What a prefix saved while the prompt was read adds, say.
  s.model.engine.gpu.bytes = 48 * 2 ** 20
  await s.generate(request({ maxTokens: 0 }))
  assert.deepEqual(s.claims, [48 * 2 ** 20])
  assert.equal(s.model.claimed, 48 * 2 ** 20)
  assert.ok(s.messages.some((m) => m.type === "done"))
})

test("token forwards count the cache's tokens in the repetition penalty", async () => {
  // Token 20 at 6 and 21 at 5: with 20 already read and a penalty of 2, 21 is likelier.
  const logits = () => {
    const l = new Float32Array(64).fill(-10)
    l[20] = 6
    l[21] = 5
    return l
  }
  const penalized = scripted([], { forwardLogits: logits })
  await penalized.generate.forward(forward([20], { repetition_penalty: 2 }))
  assert.deepEqual(forwarded(penalized.messages), [21])
  const plain = scripted([], { forwardLogits: logits })
  await plain.generate.forward(forward([20]))
  assert.deepEqual(forwarded(plain.messages), [20])
  // Tokens read by an earlier forward count too.
  const later = scripted([], { forwardLogits: logits })
  await later.generate.forward(forward([20], { repetition_penalty: 1 }))
  await later.generate.forward(forward([22], { repetition_penalty: 2 }))
  assert.deepEqual(forwarded(later.messages), [20, 21])
})

test("a token forward as long as a large context is read without a failure", async () => {
  const s = scripted([], { contextLength: 262144 })
  await s.generate.forward(forward(Array.from({ length: 140000 }, (_, i) => 20 + (i % 8))))
  assert.equal(s.model.cached.length, 140000)
  assert.equal(forwarded(s.messages).length, 1)
  await assert.rejects(s.generate.forward(forward(Array.from({ length: 130000 }, () => 20))), { code: "context-length-exceeded" })
})

test("an empty raw prompt fails before anything is read, on a fresh engine and a used one", async () => {
  const fresh = scripted([id("Hello")])
  await assert.rejects(fresh.generate(request({ chat: [], prompt: "", maxTokens: 1 })), /no tokens/)
  assert.equal(fresh.reads.logits, 0)
  assert.deepEqual(fresh.messages, [])
  // After a reply, whose last hidden row the engine still holds.
  const used = scripted([id("Hello"), EOS, id(" world")])
  await used.generate(request())
  const before = used.messages.length
  await assert.rejects(used.generate(request({ chat: [], prompt: "", maxTokens: 1, logprobs: true })), /no tokens/)
  assert.equal(used.messages.length, before)
  assert.equal(used.reads.logits, 0)
})

test("a raw prompt that ends in a thinking marker is continued as it is: no marker of the chat's is written", async () => {
  const s = scripted([id("Hello")])
  await s.generate(request({ chat: [], prompt: "Reason: <think>", thinking: undefined }))
  assert.equal(text(s.messages), "Hello")
})

test("logprobs leave out tokens whose text a stop sequence cut", async () => {
  const s = scripted([id("Hello"), id(" STOP"), id(" more")])
  await s.generate(request({ logprobs: true, stop: [" STOP"] }))
  assert.equal(text(s.messages), "Hello")
  assert.deepEqual(logprobs(s.messages).map((l) => l.token), ["Hello"])
  // Without a stop sequence, every written token is there.
  const all = scripted([id("Hello"), id(" STOP"), id(" more")])
  await all.generate(request({ logprobs: true }))
  assert.deepEqual(logprobs(all.messages).map((l) => l.token), ["Hello", " STOP", " more"])
})

test("logprobs leave out a token a stop sequence cuts into, though part of its text is written", async () => {
  // " STOP" with the stop "STOP": the reply keeps the token's space, and the token has no entry.
  const s = scripted([id("Hello"), id(" STOP"), id(" more")])
  await s.generate(request({ logprobs: true, stop: ["STOP"] }))
  assert.equal(text(s.messages), "Hello ")
  assert.deepEqual(logprobs(s.messages).map((l) => l.token), ["Hello"])
  assert.ok(!logprobs(s.messages).some((l) => new TextDecoder().decode(Uint8Array.from(l.bytes)).includes("STOP")))
})

test("without logprobs, token messages carry none and nothing is kept for them", async () => {
  const s = scripted([id("Hello"), id(" STOP"), id(" more")])
  await s.generate(request({ stop: ["STOP"] }))
  assert.equal(text(s.messages), "Hello ")
  assert.ok(s.messages.every((m) => !("logprobs" in m)))
})

test("the XML format's call marker is its special token alone: written in ordinary tokens it's text; posts say where special tokens' text starts", async () => {
  // "<tool_c"+"all>": text, so the call's grammar doesn't take over; the token <tool_call> does.
  const s = scripted([id("<tool_c"), id("all>"), id("Hello"), ...CALL])
  await s.generate(request({ tools: [weather] }))
  assert.equal(text(s.messages), "<tool_call>Hello" + callText)
  assert.ok(allows(s.stepMasks[2]!, id("Hello")), "no call after the text-written marker")
  assert.ok(!allows(s.stepMasks[4]!, id("Hello")), "held to the call after the token")
  // The posts: special offsets only on the special tokens' text.
  const tokens = s.messages.filter((m): m is Extract<WorkerResponse, { type: "token" }> => m.type === "token")
  assert.deepEqual(tokens.filter((m) => m.special).map((m) => [m.text, m.special]), [["<tool_call>", [0]], ["</tool_call>", [0]]])
  // A stop sequence that holds text back still says where in each post a special token's text starts.
  const held = scripted([id("Hello"), ...CALL])
  await held.generate(request({ tools: [weather], stop: ["Hello<tool_call>x"] }))
  let at = 0
  const starts: Array<number> = []
  for (const m of held.messages) if (m.type === "token") {
    for (const t of m.special ?? []) starts.push(at + t)
    at += m.text.length
  }
  const all = text(held.messages)
  assert.deepEqual(starts, [all.indexOf("<tool_call>"), all.indexOf("</tool_call>")])
})

/**
 * A real tokenizer over this file's ids, its tags added tokens that aren't
 * special, as in LFM3's tokenizer.json (`<tool_call>` is `"special": false`).
 */
function lfm3LikeTokenizer() {
  const special = new Set([EOS, 2, END_OF_TEXT])
  const names: Record<number, string> = { [EOS]: "<|im_end|>", 2: "<|im_start|>", [END_OF_TEXT]: "<|endoftext|>", 8: "<|pad|>" }
  const all = { ...TEXT, ...names }
  return loadTokenizer({
    tokenizerJson: {
      model: { type: "BPE", vocab: { x: 63 }, merges: [], unk_token: "x" },
      normalizer: null, pre_tokenizer: null, post_processor: null, decoder: { type: "Fuse" },
      added_tokens: Object.entries(all).map(([i, content]) => ({ id: Number(i), content, special: special.has(Number(i)) || Number(i) === 8, normalized: false }))
    },
    tokenizerConfig: { chat_template: "{% for m in messages %}{{ m.content }}{% endfor %}<think></think><tool_call></tool_call>", eos_token: "<|im_end|>", pad_token: "<|pad|>" }
  } as never)
}

test("LFM3's tags, added tokens that aren't special, reach the page's reader as tags: thinking off or on, streamed or not", async () => {
  const real = lfm3LikeTokenizer()
  assert.equal(real.isSpecial(TOOL_CALL), false, "as in LFM3's tokenizer.json")
  const read = (messages: WorkerResponse[], streamToolCalls: boolean) => {
    const reader = createReplyReader({ format: "lfm3", parseTools: true, tools: [weather], streamToolCalls, newId: () => "c" })
    const deltas = messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
    const end = reader.finish({ finishReason: "stop" })
    const all = [...deltas, ...end.deltas]
    return {
      content: all.map((d) => ("content" in d ? d.content : "")).join(""),
      reasoning: all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""),
      calls: end.calls.map((c) => [c.name, c.args])
    }
  }
  // Thinking off: the prompt ends <think></think>, and the reply is the call.
  const off = scripted([...CALL], { prompt: [2, 20, THINK, THINK_END] })
  off.model.tokenizer.createStreamDecoder = real.createStreamDecoder
  await off.generate(request({ tools: [weather], thinking: false }))
  for (const stream of [false, true]) assert.deepEqual(read(off.messages, stream), { content: "", reasoning: "", calls: [["get_weather", { city: "Oslo" }]] })
  // Thinking on: the prompt opens the thought.
  const on = scripted([id("a"), THINK_END, ...CALL], { prompt: [2, 20, THINK] })
  on.model.tokenizer.createStreamDecoder = real.createStreamDecoder
  await on.generate(request({ tools: [weather], thinking: true }))
  for (const stream of [false, true]) assert.deepEqual(read(on.messages, stream), { content: "", reasoning: "a", calls: [["get_weather", { city: "Oslo" }]] })
})

test("parallel calls with LFM3's tags as added tokens that aren't special: the second <tool_call>, after whitespace or none, is a call, thinking off or on", async () => {
  // LFM3 wrote a call, "\n\n", then the second call's `<tool_call>`: the mask allowed it (by id) and the grammar threw on it,
  // reading the token by its text. llama.cpp master's qwen3-coder grammar: `</tool_call>` space (`<tool_call>` "\n" call)*,
  // its tags matched by id alone (p.token, opaque tokens).
  const real = lfm3LikeTokenizer()
  const read = (messages: WorkerResponse[]) => {
    const reader = createReplyReader({ format: "lfm3", parseTools: true, tools: [weather], streamToolCalls: false, newId: () => "c" })
    for (const m of messages) if (m.type === "token") reader.push(m.text, m.special)
    return reader.finish({ finishReason: "stop" }).calls.map((c) => [c.name, c.args])
  }
  for (const between of [[id("\n\n")], []]) {
    for (const thinking of [false, true]) {
      const s = scripted([...(thinking ? [id("a"), THINK_END] : []), ...CALL, ...between, ...CALL], { prompt: thinking ? [2, 20, THINK] : [2, 20, THINK, THINK_END] })
      s.model.tokenizer.isSpecial = real.isSpecial
      s.model.tokenizer.createStreamDecoder = real.createStreamDecoder
      await s.generate(request({ tools: [weather], thinking }))
      const label = `between ${JSON.stringify(between.map((t) => TEXT[t]))}, thinking ${thinking}`
      assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
      assert.equal(done(s.messages).finishReason, "stop", label)
      assert.deepEqual(read(s.messages), [["get_weather", { city: "Oslo" }], ["get_weather", { city: "Oslo" }]], label)
    }
  }
})

test("thinking off, no budget: a <think> LFM3 would write after its template's <think></think> is refused; no reasoning_content, streamed or not, an answer or a call after it", async () => {
  const real = lfm3LikeTokenizer()
  const read = (messages: WorkerResponse[], streamToolCalls: boolean) => {
    const reader = createReplyReader({ format: "lfm3", parseTools: true, tools: [weather], streamToolCalls, newId: () => "c" })
    const deltas = messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
    const end = reader.finish({ finishReason: "stop" })
    const all = [...deltas, ...end.deltas]
    return {
      reasoningDeltas: all.filter((d) => "reasoning_content" in d).length,
      content: all.map((d) => ("content" in d ? d.content : "")).join(""),
      calls: end.calls.map((c) => [c.name, c.args])
    }
  }
  // The model's first choice is a <think> of its own: refused, its next choice is written.
  const cases = [
    { label: "answer", after: [[id("Hello")], [id(" world")]], tools: false, toolChoice: undefined, want: { reasoningDeltas: 0, content: "Hello world", calls: [] } },
    { label: "call", after: CALL.map((t) => [t]), tools: true, toolChoice: undefined, want: { reasoningDeltas: 0, content: "", calls: [["get_weather", { city: "Oslo" }]] } },
    { label: "required call", after: CALL.map((t) => [t]), tools: true, toolChoice: "required" as const, want: { reasoningDeltas: 0, content: "", calls: [["get_weather", { city: "Oslo" }]] } }
  ]
  for (const c of cases)
    for (const speculative of [false, true]) {
      const label = `${c.label}, speculative ${speculative}`
      const s = scripted([], { ranked: [[THINK, ...c.after[0]!], ...c.after.slice(1)], prompt: [2, 20, THINK, THINK_END], drafting: speculative })
      s.model.tokenizer.createStreamDecoder = real.createStreamDecoder
      await s.generate(request({ thinking: false, speculative, ...(c.tools && { tools: [weather] }), ...(c.toolChoice && { toolChoice: c.toolChoice }) }))
      assert.equal(done(s.messages).stats.thinkingTokens, 0, label)
      for (const stream of [false, true]) assert.deepEqual(read(s.messages, stream), c.want, `${label}, stream ${stream}`)
    }
})

test("a structured answer's reasoning can't end in the XML format's call marker (llama.cpp's grammar excludes it): the answer is the JSON alone", async () => {
  // llama.cpp master's qwen3-coder handler with a response_format: the reasoning runs until `</think>` or `<tool_call>`,
  // and its grammar's body excludes both tokens; only `</think>` closes it, so `<tool_call>` is never drawn there.
  const real = lfm3LikeTokenizer()
  const schema = { type: "object", properties: { city: { type: "string" } }, required: ["city"] }
  // The model would rather write the call marker in its thought than close it; the prompt's "b a <tool_call> {" drafts it too.
  const prompt = [2, 20, id("b"), id("a"), TOOL_CALL, id("{"), 2, 20, THINK]
  const ranked = [[id("b")], [id("a")], [TOOL_CALL, THINK_END], ...json.map((t) => [t])]
  for (const speculative of [false, true]) {
    const j = jsonConstraint(id("}"))
    const s = scripted([], { ranked, drafting: speculative, constraint: () => j.constraint, prompt })
    s.model.tokenizer.createStreamDecoder = real.createStreamDecoder
    await s.generate(request({ outputSchema: schema, thinking: true, speculative }))
    const label = `speculative ${speculative}`
    assert.ok(s.stepMasks.length > 0 && s.stepMasks.every((m) => !allows(m, TOOL_CALL)), label)
    assert.deepEqual(j.accepted, [...json, EOS], label)
    assert.equal(done(s.messages).finishReason, "stop", label)
    // The public response as the client reads it (no tools parsed beside a schema), streamed or not.
    for (const streamToolCalls of [false, true]) {
      const reader = createReplyReader({ format: "lfm3", parseTools: false, streamToolCalls })
      const deltas = s.messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
      const all = [...deltas, ...reader.finish({ finishReason: "stop" }).deltas]
      const content = all.map((d) => ("content" in d ? d.content : "")).join("")
      assert.deepEqual(JSON.parse(content), { city: "Oslo" }, label)
      assert.equal(all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""), "ba", label)
    }
  }
})

test("a structured answer never draws the tags llama.cpp's grammar names as tokens; `</tool_call>`, which it doesn't name, is the JSON's text", async () => {
  // llama.cpp master: a token a grammar names (qwen3-coder's response-format grammar names `<think>`, `</think>` and
  // `<tool_call>` in its reasoning, thinking on or off) never matches the grammar's characters (llama_grammar_reject_step,
  // `tok.opaque`), so a JSON string can't hold one; `</tool_call>` isn't named, so its text (token_to_piece) is characters.
  const real = lfm3LikeTokenizer()
  const schema = { type: "object", properties: { city: { type: "string" } }, required: ["city"] }
  for (const thinking of [false, true])
    for (const withTools of [false, true]) {
      const label = `thinking ${thinking}, tools ${withTools}`
      // An answer's grammar that takes any token, so only the tags' refusal decides; it's complete at its "}".
      let last = -1
      const anything = { vocabSize: 64, eosTokenId: EOS, get complete() { return last === id("}") }, computeMask: () => new Uint32Array(2).fill(0xffffffff),
        accept: (t: number) => { if (t !== EOS) last = t }, clone() { return this }, dispose: () => {} } as unknown as Constraint
      // The model would rather write each tag in the answer's string, `</tool_call>` last.
      const ranked = [...(thinking ? [[id("a")], [THINK_END]] : []), [id("{")], [id("\"city\"")], [id(":")], [id("\"")], [THINK, THINK_END, TOOL_CALL, TOOL_CALL_END], [id("\"")], [id("}")]]
      const s = scripted([], { ranked, constraint: () => anything, prompt: thinking ? [2, 20, THINK] : [2, 20, THINK, THINK_END] })
      s.model.tokenizer.createStreamDecoder = real.createStreamDecoder
      await s.generate(request({ outputSchema: schema, thinking, ...(withTools && { tools: [weather] }) }))
      const answer = s.stepMasks.slice(thinking ? 2 : 0)
      assert.ok(answer.length > 0 && answer.every((m) => !allows(m, THINK) && !allows(m, THINK_END) && !allows(m, TOOL_CALL) && allows(m, TOOL_CALL_END)), label)
      assert.equal(done(s.messages).finishReason, "stop", label)
      for (const streamToolCalls of [false, true]) {
        const reader = createReplyReader({ format: "lfm3", parseTools: false, tools: withTools ? [weather] : [], streamToolCalls })
        const deltas = s.messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
        const end = reader.finish({ finishReason: "stop" })
        const all = [...deltas, ...end.deltas]
        assert.deepEqual(JSON.parse(all.map((d) => ("content" in d ? d.content : "")).join("")), { city: "</tool_call>" }, label)
        assert.equal(all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""), thinking ? "a" : "", label)
        assert.equal(end.calls.length, 0, label)
      }
    }
})


// The sampling paths a reply can take: the GPU's own pick (greedy), the GPU's candidates sampled here, and every
// logit read back (logprobs). The refusal must be the same on each.
const PATHS = [
  { label: "GPU greedy", extra: { sampling: { temperature: 0, top_k: 1, repetition_penalty: 1 } } },
  { label: "GPU sampled", extra: { sampling: { temperature: 0.7, top_k: 40, repetition_penalty: 1 }, seed: 1 } },
  { label: "CPU", extra: { sampling: { temperature: 0, top_k: 1, repetition_penalty: 1 }, logprobs: true } }
] as const

test("a budget cuts LFM3's thought, then it would open another and call a tool: no tags in the answer, no second reasoning, the call read, streamed or not, on every sampling path, speculative or not", async () => {
  // DeckGen with a small budget: `</think>` forced mid-sentence, then LFM3 wrote `<think>…</think>` and the call.
  // llama.cpp master re-arms the budget and reads that second thought into content, raw tags included.
  const real = lfm3LikeTokenizer()
  const read = (messages: WorkerResponse[], streamToolCalls: boolean) => {
    const reader = createReplyReader({ format: "lfm3", parseTools: true, tools: [weather], streamToolCalls, newId: () => "c" })
    const deltas = messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
    const end = reader.finish({ finishReason: "stop" })
    const all = [...deltas, ...end.deltas]
    return {
      content: all.map((d) => ("content" in d ? d.content : "")).join(""),
      reasoning: all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""),
      calls: end.calls.map((c) => [c.name, c.args])
    }
  }
  // Each position: the model's first choice, then the next one. After the thought: <think> first, then the call.
  const cut = [[id("a")], [id("b")]], closed = [[id("a")], [THINK_END]]
  for (const [how, thought] of [["cut by the budget", cut], ["closed by the model", closed]] as const)
    for (const path of PATHS)
      for (const speculative of [false, true]) {
        const label = `${how}, ${path.label}, speculative ${speculative}`
        const ranked = [...thought, ...CALL.map((t) => [THINK, t])]
        const s = scripted([], { ranked, prompt: [2, 20, THINK], drafting: speculative })
        s.model.tokenizer.createStreamDecoder = real.createStreamDecoder
        await s.generate(request({ thinking: true, thinkingBudgetTokens: 1, speculative, tools: [weather], ...path.extra }))
        assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
        assert.equal(text(s.messages), "<think>a</think>" + callText, label)
        assert.equal(done(s.messages).stats.thinkingTokens, 1, label)
        for (const stream of [false, true])
          assert.deepEqual(read(s.messages, stream), { content: "", reasoning: "a", calls: [["get_weather", { city: "Oslo" }]] }, `${label}, stream ${stream}`)
      }
})

test("property: the refused <think> and the budget agree, on every sampling path, speculative or not: never a thought after the budget's has ended, and nothing refused before", async () => {
  const { ThinkingBudget } = await import("./thinking-budget.js")
  const random = seededUniforms(7)
  const pool = [THINK, THINK, THINK_END, id("a"), id("b"), id("Hello"), id(" world")]
  const prompts = [[2, 20, THINK], [2, 20, THINK, THINK_END], [2, 20, 21]]
  for (let run = 0; run < 120; run++) {
    const at = (n: number) => Math.floor(random(run * 64 + n) * 0.999999 * pool.length)
    // Random rankings of two: a refused first choice always has a second, never <think>.
    const ranked = Array.from({ length: 10 }, (_, i) => [pool[at(2 * i)]!, pool.slice(2)[at(2 * i + 1) % (pool.length - 2)]!])
    ranked.push([EOS])
    const prompt = prompts[run % prompts.length]!
    const limit = run % 4
    const thinking = run % 5 === 0 ? false : true
    const path = PATHS[run % PATHS.length]!
    const speculative = run % 2 === 0
    const label = `run ${run}: ${JSON.stringify(ranked.map((r) => r.map((t) => TEXT[t])))} prompt ${prompt} budget ${limit} thinking ${thinking} ${path.label} speculative ${speculative}`
    const s = scripted([], { ranked, prompt, drafting: speculative })
    await s.generate(request({ thinking, thinkingBudgetTokens: limit, speculative, ...path.extra }))
    assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
    // The reply's tokens through a budget of their own, fed the generation prompt as the worker feeds its own.
    const reply = s.model.cached.slice(prompt.length)
    const budget = new ThinkingBudget(thinking ? limit : 0, THINK, THINK_END, (t) => new TextEncoder().encode(TEXT[t] ?? ""))
    const opening = prompt.slice(prompt.lastIndexOf(2))
    budget.prefill(opening)
    // (Read as the worker reads it: its tags are special tokens.)
    const thought = createThinkingTracker({ startsInThinking: opening.lastIndexOf(THINK) > opening.lastIndexOf(THINK_END), format: "lfm3" })
    let ended = budget.ended
    for (const t of reply) {
      if (ended) assert.notEqual(t, THINK, `${label}: a <think> after the thought ended`)
      if (t !== EOS) thought.observe(TEXT[t] ?? "", new TextEncoder().encode(TEXT[t] ?? ""), t < 10 && TEXT[t] ? TEXT[t] : undefined)
      budget.observe(t, thought, () => [])
      ended = budget.ended
    }
    // Refused on the GPU exactly when the thought ended (the CPU path refuses it in its own logits).
    assert.equal(s.refused.has(THINK), path.label !== "CPU" && ended, label)
    // The same rankings give the same reply on each path, drafts or none.
    const again = scripted([], { ranked, prompt, drafting: !speculative })
    await again.generate(request({ thinking, thinkingBudgetTokens: limit, speculative: !speculative, ...PATHS[(run + 1) % PATHS.length]!.extra }))
    assert.equal(text(again.messages), text(s.messages), `${label}: another path`)
  }
})

test("a </think> accepted from a draft refuses <think> in the rows after it too, which were read before the close", async () => {
  // The prompt holds "a b c d </think> <think>", so a thought of "a b c d" drafts "</think> <think> …" after it.
  const prompt = [2, 20, id("a"), id("b"), id("c"), id("d"), THINK_END, THINK, id("e"), 2, 20, THINK]
  const ranked = [[id("a")], [id("b")], [id("c")], [id("d")], [THINK_END], [THINK, id("Hello")], [id(" world")]]
  for (const path of PATHS)
    for (const speculative of [false, true]) {
      const label = `${path.label}, speculative ${speculative}`
      const s = scripted([], { ranked, drafting: true, prompt })
      await s.generate(request({ thinking: true, thinkingBudgetTokens: 64, speculative, ...path.extra }))
      assert.equal(text(s.messages), "<think>abcd</think>Hello world", label)
      if (speculative && path.label !== "CPU") assert.ok((done(s.messages).stats.draftsKept ?? 0) > 0, `${label}: the close came from a draft`)
    }
})

test("reasoning_budget_message: at the budget its tokens are forced, then </think>, as llama.cpp forces them; they don't count; budget 0 and N, every sampling path, speculative or not", async () => {
  // llama.cpp master: reasoning_budget_forced = tokenize(message, parse_special) + the end tag (tools/server/server-schema.cpp).
  const messages: Record<string, number[]> = { "\n\nd": [id("\n\n"), id("d")], "d</think>": [id("d"), THINK_END] }
  const cases = [
    { limit: 2, message: "\n\nd", ranked: [[id("a")], [id("b")], [id("c")], [id("c")], [id("c")], [id("Hello")], [id(" world")]], want: "<think>ab\n\nd</think>Hello world", thinking: 2 },
    { limit: 0, message: "\n\nd", ranked: [[id("c")], [id("c")], [id("c")], [id("Hello")], [id(" world")]], want: "<think>\n\nd</think>Hello world", thinking: 0 },
    // A message holding the end tag ends the forcing there, as llama.cpp's end matcher does.
    { limit: 1, message: "d</think>", ranked: [[id("a")], [id("c")], [id("c")], [id("Hello")], [id(" world")]], want: "<think>ad</think>Hello world", thinking: 1 }
  ]
  for (const c of cases)
    for (const path of PATHS)
      for (const speculative of [false, true]) {
        const label = `budget ${c.limit}, ${JSON.stringify(c.message)}, ${path.label}, speculative ${speculative}`
        const s = scripted([], { ranked: c.ranked, prompt: [2, 20, THINK], drafting: speculative })
        const encode = s.model.tokenizer.encode
        const asked: Array<[string, unknown]> = []
        s.model.tokenizer.encode = ((text: string, options?: unknown) => {
          if (text in messages) { asked.push([text, options]); return messages[text]! }
          return encode(text)
        }) as typeof encode
        await s.generate(request({ thinking: true, thinkingBudgetTokens: c.limit, thinkingBudgetMessage: c.message, speculative, ...path.extra }))
        assert.equal(text(s.messages), c.want, label)
        assert.deepEqual(asked, [[c.message, { addSpecialTokens: false }]], label)
        const { stats } = done(s.messages)
        assert.equal(stats.thinkingTokens, c.thinking, label)
        assert.equal(stats.thinkingBudgetExhausted, true, label)
      }
  // A thought the model closes before the budget forces nothing; thinking off (webgllm's own budget of 0) takes no message.
  const early = scripted([id("a"), THINK_END, id("Hello")], { prompt: [2, 20, THINK] })
  await early.generate(request({ thinking: true, thinkingBudgetTokens: 4, thinkingBudgetMessage: "\n\nd" }))
  assert.equal(text(early.messages), "<think>a</think>Hello")
  const off = scripted([], { ranked: [[THINK], [id("a")], [id("Hello")]], prompt: [2, 20, 21] })
  await off.generate(request({ thinking: false, thinkingBudgetMessage: "\n\nd" }))
  assert.equal(text(off.messages), "<think></think>Hello")
})

test("LFM3's own budget message, through chat completions to the worker: forced before </think> when a budget above 0 cuts the thought; at a budget of 0, without a budget and with thinking off, the close alone or nothing; a request's message replaces it and \"\" turns it off", async () => {
  const MESSAGE = [id("\n\n"), id("d")]
  const run = async (fields: Record<string, unknown>, ranked: Array<number[]>, prompt = [2, 20, THINK]) => {
    const { generate } = planCompletion({ model: "LiquidAI/LFM3-1.7B-GGUF", messages: [{ role: "user", content: "Hi" }], ...fields })
    const s = scripted([], { ranked, prompt })
    const encode = s.model.tokenizer.encode
    s.model.tokenizer.encode = ((text: string) =>
      text === LFM3_BUDGET_MESSAGE ? MESSAGE : text === "Go." ? [id("c")] : text === "\n```" ? [id("\n"), id("```")] : encode(text)) as typeof encode
    await s.generate(request({
      ...(generate.thinking !== undefined && { thinking: generate.thinking }),
      ...(generate.thinking === undefined && { thinking: true }),
      ...(generate.thinkingBudgetTokens !== undefined && { thinkingBudgetTokens: generate.thinkingBudgetTokens }),
      ...(generate.thinkingBudgetMessage !== undefined && { thinkingBudgetMessage: generate.thinkingBudgetMessage }),
      ...(generate.thinkingBudgetCloses !== undefined && { thinkingBudgetCloses: generate.thinkingBudgetCloses })
    }))
    return text(s.messages)
  }
  // Two thought tokens, then a place for each forced token, then the answer.
  const thought = (forced: number) => [[id("a")], [id("b")], ...Array.from({ length: forced }, () => [id("c")]), [id("Hello")], [id(" world")]]
  assert.equal(await run({ reasoning_budget_tokens: 2 }, thought(3)), "<think>ab\n\nd</think>Hello world")
  // A thought cut inside an open code fence: the fence is closed, then the message, then </think>.
  const fenced = [[id("a")], [id("\n")], [id("```")], [id("\n")], [id("b")], ...Array.from({ length: 5 }, () => [id("c")]), [id("Hello")], [id(" world")]]
  assert.equal(await run({ reasoning_budget_tokens: 5 }, fenced), "<think>a\n```\nb\n```\n\nd</think>Hello world")
  // A request's own message closes nothing.
  assert.equal(await run({ reasoning_budget_tokens: 5, reasoning_budget_message: "Go." }, fenced.slice(0, 7).concat([[id("Hello")], [id(" world")]])), "<think>a\n```\nbc</think>Hello world")
  assert.equal(await run({ reasoning_budget_tokens: 2, reasoning_budget_message: "Go." }, thought(2)), "<think>abc</think>Hello world")
  assert.equal(await run({ reasoning_budget_tokens: 2, reasoning_budget_message: "" }, thought(1)), "<think>ab</think>Hello world")
  // A budget of 0 cuts no thought: the close alone.
  assert.equal(await run({ reasoning_budget_tokens: 0 }, [[id("c")], [id("Hello")], [id(" world")]]), "<think></think>Hello world")
  // No budget: the model closes its own thought, nothing forced.
  assert.equal(await run({}, [[id("a")], [THINK_END], [id("Hello")], [id(" world")]]), "<think>a</think>Hello world")
  // Thinking off: its budget of 0 is webgllm's own, and takes no message.
  assert.equal(await run({ reasoning_effort: "none", reasoning_budget_tokens: 2 }, [[THINK], [id("a")], [id("Hello")]], [2, 20, 21]), "<think></think>Hello")
})

test("in the XML format a call's opening marker ends the budget's thought, as llama.cpp's end tags hold it: nothing forced lands in the call's arguments, message or none, on every sampling path, speculative or not", async () => {
  // llama.cpp master's qwen3-coder handler: thinking_end_tags = { "</think>", "<tool_call>" } (common/parsers/qwen3-coder.cpp),
  // the reasoning budget's end sequences (tools/server/server-common.cpp, reasoning_budget_end_tags), so the
  // budget is done at `<tool_call>` and never forces its message or `</think>` into the call.
  const real = lfm3LikeTokenizer()
  for (const message of [undefined, " more"])
    for (const tags of ["special", "LFM3's added tokens"] as const)
      for (const path of PATHS)
        for (const speculative of [false, true]) {
          const label = `message ${JSON.stringify(message)}, ${tags}, ${path.label}, speculative ${speculative}`
          // A budget of 3 runs out at the city's value: <tool_call>, the function, the parameter.
          const s = scripted([], { ranked: CALL.map((t) => [t]), prompt: [2, 20, THINK], drafting: speculative })
          if (tags !== "special") {
            s.model.tokenizer.isSpecial = real.isSpecial
            s.model.tokenizer.createStreamDecoder = real.createStreamDecoder
          }
          const encode = s.model.tokenizer.encode
          s.model.tokenizer.encode = ((t: string) => (t === " more" ? [id(" more")] : encode(t))) as typeof encode
          await s.generate(request({ thinking: true, thinkingBudgetTokens: 3, ...(message && { thinkingBudgetMessage: message }), speculative, tools: [weather], ...path.extra }))
          assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
          assert.equal(text(s.messages), "<think>" + callText, label)
          const reader = createReplyReader({ format: "lfm3", parseTools: true, tools: [weather], streamToolCalls: false, newId: () => "c" })
          for (const m of s.messages) if (m.type === "token") reader.push(m.text, m.special)
          assert.deepEqual(reader.finish({ finishReason: "stop" }).calls.map((c) => [c.name, c.args]), [["get_weather", { city: "Oslo" }]], label)
          // The call isn't thought: the budget counted nothing, and never ran out.
          assert.equal(done(s.messages).stats.thinkingTokens, 0, label)
          assert.equal(done(s.messages).stats.thinkingBudgetExhausted, false, label)
        }
})

test("continuing an open thought with thinking off: the prompt's reasoning text doesn't stand in for the close, so </think> is forced first; no reasoning streamed, on every sampling path, speculative or not", async () => {
  // LFM3's template continuing an assistant message whose reasoning is "a" ends the prompt `<think>a`. The zero budget
  // starts forcing at `<think>`; "a" isn't the close, so the close is still to force. (llama.cpp master's sampler counts
  // any prompt token as a forced one, common/reasoning-budget.cpp, REASONING_BUDGET_FORCING: there the thought stays open.)
  const chat = [{ role: "user" as const, content: "Hi" }, { role: "assistant" as const, content: "", reasoning_content: "a" }]
  for (const path of PATHS)
    for (const speculative of [false, true]) {
      const label = `${path.label}, speculative ${speculative}`
      const s = scripted([], { ranked: [[id("b")], [id("Hello")], [id(" world")]], prompt: [2, 20, 2, 20, THINK, id("a")], drafting: speculative })
      await s.generate(request({ chat, thinking: false, speculative, ...path.extra }))
      assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
      assert.equal(text(s.messages), "<think></think>Hello world", label)
      const reader = createReplyReader({ format: "lfm3", parseTools: false, streamToolCalls: false })
      const deltas = s.messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
      const all = [...deltas, ...reader.finish({ finishReason: "stop" }).deltas]
      assert.equal(all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""), "", label)
      assert.equal(all.map((d) => ("content" in d ? d.content : "")).join(""), "Hello world", label)
      assert.equal(done(s.messages).stats.thinkingTokens, 0, label)
    }
})

test("LFM2's tags are text: a <think> written in ordinary tokens opens the budget's thought as the token would (thinking off closes it at once), and once the thought has ended it's refused as the token is; no reasoning either way, on every sampling path, speculative or not", async () => {
  // LFM2's reply reader reads `<think>` as the reply's first text in any tokens (common/parsers/lfm2.cpp, p.literal);
  // the budget and the refusal of a new thought must recognize the same opening. (llama.cpp master's budget starts at
  // the `<think>` token alone, so there a thought opened in text runs unbounded while its parser reads it as reasoning.)
  const LFM2 = "LiquidAI/LFM2.5-1.2B-Instruct-GGUF"
  const read = (messages: WorkerResponse[]) => {
    const reader = createReplyReader({ format: "lfm2", parseTools: false, streamToolCalls: false })
    const deltas = messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
    const all = [...deltas, ...reader.finish({ finishReason: "stop" }).deltas]
    return { reasoning: all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""), content: all.map((d) => ("content" in d ? d.content : "")).join("") }
  }
  for (const path of PATHS)
    for (const speculative of [false, true]) {
      const label = `${path.label}, speculative ${speculative}`
      // Thinking off, a template that leaves the thought out: "<" "thi" "nk>" opens it, the budget of 0 closes it at once.
      // (The prompt's "< thi nk> hm" drafts the rest after "<".)
      const spelled = [id("<"), id("thi"), id("nk>"), id(" hm")]
      const opened = scripted([], { ranked: [...spelled.map((t) => [t]), [id("Hello")], [id(" world")]], prompt: [2, 20, 21, ...spelled, 2, 20, 21], drafting: speculative })
      await opened.generate(request({ model: LFM2, thinking: false, speculative, ...path.extra }))
      assert.equal(opened.messages.find((m) => m.type === "error"), undefined, label)
      assert.equal(text(opened.messages), "<think></think>Hello world", `${label}: opened in text`)
      assert.deepEqual(read(opened.messages), { reasoning: "", content: "Hello world" }, `${label}: opened in text`)
      assert.equal(done(opened.messages).stats.thinkingTokens, 0, label)
      // The prompt ended the thought (thinking off's `<think></think>`): "<" "thi" may be text, but not "nk>" after them,
      // drafted or not (the prompt's "<think></think>< thi nk> hm" drafts the rest after "<", each draft its own mask).
      const closed = scripted([], { ranked: [[id("<")], [id("thi")], [id("nk>"), id("Hello")], [id(" world")]], prompt: [2, 20, THINK, THINK_END, ...spelled, 2, 20, THINK, THINK_END], drafting: speculative })
      await closed.generate(request({ model: LFM2, thinking: false, speculative, ...path.extra }))
      assert.equal(closed.messages.find((m) => m.type === "error"), undefined, label)
      assert.equal(text(closed.messages), "<thiHello world", `${label}: after the prompt's close`)
      assert.deepEqual(read(closed.messages), { reasoning: "", content: "<thiHello world" }, `${label}: after the prompt's close`)
    }
})


// LFM2's tags as its reply reader reads them: text, in any tokens. Its reader, and the thought it streams.
const LFM2_MODEL = "LiquidAI/LFM2.5-1.2B-Instruct-GGUF"
const readLfm2 = (messages: WorkerResponse[]) => {
  const reader = createReplyReader({ format: "lfm2", parseTools: false, streamToolCalls: false })
  const deltas = messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
  const all = [...deltas, ...reader.finish({ finishReason: "stop" }).deltas]
  return { reasoning: all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""), content: all.map((d) => ("content" in d ? d.content : "")).join("") }
}
/** Text as the scripted vocabulary's words, longest first; null where it has none for it. */
const spell = (text: string): number[] | null => {
  const ids: number[] = []
  for (let at = 0; at < text.length;) {
    let best = -1
    for (const [t, w] of Object.entries(TEXT)) if (Number(t) >= 10 && Number(t) < 10 + words.length && w && text.startsWith(w, at) && (best < 0 || w.length > TEXT[best]!.length)) best = Number(t)
    if (best < 0) return null
    ids.push(best)
    at += TEXT[best]!.length
  }
  return ids
}
/** A scripted model whose tokenizer reads `message` as its one token " more", and the rest of a close in ordinary tokens. */
const withMessage = (s: ReturnType<typeof scripted>) => {
  const encode = s.model.tokenizer.encode
  s.model.tokenizer.encode = ((t: string) => (t === " more" ? [id(" more")] : "</think>".endsWith(t) && t !== "</think>" && t ? spell(t)! : encode(t))) as typeof encode
  return s
}

test("LFM2's </think> written in ordinary tokens ends the budget's thought as the token would: nothing counted or forced after the reader's close, message or none, on every sampling path, speculative or not", async () => {
  // A budget of 5 the thought doesn't reach: "a", then the close in text (split anywhere, text after it or none).
  for (const close of [["</", "think", ">"], ["</", "think", ">The"], ["</thi", "nk>"], ["</thi", "nk>{"]])
    for (const message of [undefined, " more"])
      for (const path of PATHS)
        for (const speculative of [false, true]) {
          const label = `${JSON.stringify(close)}, message ${JSON.stringify(message)}, ${path.label}, speculative ${speculative}`
          const after = close.join("").slice("</think>".length)
          const ranked = [[THINK], [id("a")], ...close.map((p) => [id(p)]), [id("Hello")], [id(" world")], [id(".")], [id(".")]]
          const s = withMessage(scripted([], { ranked, prompt: [2, 20, THINK, id("a"), ...close.map(id), id("Hello"), 2, 20, 21], drafting: speculative }))
          await s.generate(request({ model: LFM2_MODEL, thinking: true, thinkingBudgetTokens: 5, ...(message && { thinkingBudgetMessage: message }), speculative, ...path.extra }))
          assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
          assert.equal(text(s.messages), `<think>a</think>${after}Hello world..`, label)
          assert.deepEqual(readLfm2(s.messages), { reasoning: "a", content: `${after}Hello world..` }, label)
          const { stats } = done(s.messages)
          assert.equal(stats.thinkingTokens, 1, label)
          assert.equal(stats.thinkingBudgetExhausted, false, label)
        }
})

test("LFM2's <think> written in ordinary tokens with text after it in its last token: thinking off refuses that token (the tag alone is closed at once); a budget counts the text as the thought's; on every sampling path, speculative or not", async () => {
  for (const open of [["<", "think", ">The"], ["<thi", "nk>{"], ["<", "thi", "nk>{"]])
    for (const path of PATHS)
      for (const speculative of [false, true]) {
        const label = `${JSON.stringify(open)}, ${path.label}, speculative ${speculative}`
        const bare = open.at(-1)!.startsWith(">") ? ">" : "nk>"
        const trailing = open.join("").slice("<think>".length)
        const head = open.slice(0, -1).map((p) => [id(p)])
        const prompt = [2, 20, 21, ...open.map(id), id("Hello"), 2, 20, 21]
        // Thinking off: the model would rather write the tag with text after it; refused, it writes the tag alone,
        // which the budget of 0 closes at once.
        const off = scripted([], { ranked: [...head, [id(open.at(-1)!), id(bare)], [id(" hm")], [id("Hello")], [id(" world")]], prompt, drafting: speculative })
        await off.generate(request({ model: LFM2_MODEL, thinking: false, speculative, ...path.extra }))
        assert.equal(off.messages.find((m) => m.type === "error"), undefined, label)
        assert.equal(text(off.messages), "<think></think>Hello world", `${label}: thinking off`)
        assert.deepEqual(readLfm2(off.messages), { reasoning: "", content: "Hello world" }, `${label}: thinking off`)
        assert.equal(done(off.messages).stats.thinkingTokens, 0, `${label}: thinking off`)
        // A budget of 1: the text after the tag is the thought's one token, then the close is forced.
        const one = scripted([], { ranked: [...head, [id(open.at(-1)!)], [id(" hm")], [id("Hello")], [id(" world")]], prompt, drafting: speculative })
        await one.generate(request({ model: LFM2_MODEL, thinking: true, thinkingBudgetTokens: 1, speculative, ...path.extra }))
        assert.equal(text(one.messages), `<think>${trailing}</think>Hello world`, `${label}: budget 1`)
        assert.deepEqual(readLfm2(one.messages), { reasoning: trailing, content: "Hello world" }, `${label}: budget 1`)
        assert.equal(done(one.messages).stats.thinkingTokens, 1, `${label}: budget 1`)
      }
})

test("a stop sequence matching inside the budget's forced </think>, or in the text after it, ends the reply where the close began: no piece of the tag is posted, so thinking off (LFM2) and a zero budget (LFM3) stream no reasoning; on every sampling path, speculative or not", async () => {
  // llama.cpp master matches stop strings in forced text too: thinking off's forced close cut by "/thi" stops after
  // that token, streaming nothing of it (its final message holds "<" as content). webgllm's reply is its stream.
  const read = (format: "lfm2" | "lfm3", messages: WorkerResponse[]) => {
    const reader = createReplyReader({ format, parseTools: false, streamToolCalls: false })
    const deltas = messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
    const all = [...deltas, ...reader.finish({ finishReason: "stop" }).deltas]
    return all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join("")
  }
  // (Some stop sequences start in the tag and end in the text after it, which the filter held the tag's end back for.)
  for (const stop of ["/think", "/thi", "</think>", "think>", ">", "<", "</", ">\n", "k>\n\nH", "</think>\n"])
    for (const path of PATHS)
      for (const speculative of [false, true]) {
        const label = `stop ${JSON.stringify(stop)}, ${path.label}, speculative ${speculative}`
        // LFM2, thinking off: "<" "thi" "nk>" opens the thought in text, the budget of 0 forces </think> at once.
        const spelled = [id("<"), id("thi"), id("nk>"), id(" hm")]
        const lfm2 = scripted([], { ranked: [...spelled.map((t) => [t]), [id("\n\n")], [id("Hello")], [id(" world")]], prompt: [2, 20, 21, ...spelled, 2, 20, 21], drafting: speculative })
        await lfm2.generate(request({ model: LFM2_MODEL, thinking: false, stop: [stop], speculative, ...path.extra }))
        assert.equal(lfm2.messages.find((m) => m.type === "error"), undefined, label)
        assert.equal(read("lfm2", lfm2.messages), "", `${label}: LFM2`)
        assert.equal(done(lfm2.messages).stats.thinkingTokens, 0, `${label}: LFM2`)
        // LFM3, a zero budget: its template opened the thought, the budget forces the </think> token at once.
        const lfm3 = scripted([], { ranked: [[id("a")], [id("\n\n")], [id("Hello")]], prompt: [2, 20, THINK] })
        await lfm3.generate(request({ thinking: true, thinkingBudgetTokens: 0, stop: [stop], speculative, ...path.extra }))
        assert.equal(lfm3.messages.find((m) => m.type === "error"), undefined, label)
        assert.equal(read("lfm3", lfm3.messages), "", `${label}: LFM3`)
        // LFM3's own </think> token, no budget: the thought is "a" or nothing, never a piece of the tag.
        const own = scripted([], { ranked: [[id("a")], [THINK_END], [id("\n\n")], [id("Hello")]], prompt: [2, 20, THINK] })
        await own.generate(request({ thinking: true, stop: [stop], speculative, ...path.extra }))
        assert.equal(own.messages.find((m) => m.type === "error"), undefined, label)
        assert.ok(["", "a"].includes(read("lfm3", own.messages)), `${label}: LFM3's own close`)
        // No piece of a tag is posted: the reply ends before the tag or after it.
        for (const s of [lfm2, lfm3, own]) {
          const posted = text(s.messages)
          assert.ok(!/<\/?t?h?i?n?k?$/.test(posted) || posted.endsWith("<think>") || posted.endsWith("</think>"), `${label}: ${JSON.stringify(posted)}`)
        }
      }
})

test("the thinking tokens are the tokens of the thought the reader shows: none for a thought of whitespace alone or an empty one (a token spanning both tags too), and none for whitespace the XML reader leaves out; LFM2, LFM3 and Qwen3.5's prompt, budget or none, on every sampling path, speculative or not", async () => {
  // llama.cpp master's parser drops reasoning of whitespace alone (common/chat-peg-parser.cpp) and its server reports no
  // reasoning count (no completion_tokens_details, no count in timings): the count follows what the reader shows.
  const FREE = 10 + words.length
  const extra = ["<think", "></", "think>", " \n"]
  extra.forEach((w, i) => { TEXT[FREE + i] = w })
  const x = (w: string) => FREE + extra.indexOf(w)
  const read = (format: "lfm2" | "lfm3", messages: WorkerResponse[]) => {
    const reader = createReplyReader({ format, parseTools: false, streamToolCalls: false })
    const deltas = messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
    const all = [...deltas, ...reader.finish({ finishReason: "stop" }).deltas]
    return all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join("")
  }
  const cases = [
    // LFM2: tags as text; `></` spans both.
    { model: LFM2_MODEL, prompt: [2, 20, 21], reply: [x("<think"), x("></"), x("think>"), id("Hello")], reasoning: "", tokens: 0 },
    { model: LFM2_MODEL, prompt: [2, 20, 21], reply: [THINK, id("\n\n"), x(" \n"), THINK_END, id("Hello")], reasoning: "", tokens: 0 },
    { model: LFM2_MODEL, prompt: [2, 20, 21], reply: [THINK, id("\n\n"), id("a"), THINK_END, id("Hello")], reasoning: "\n\na", tokens: 2 },
    // LFM3: its template opened the thought.
    { model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK], reply: [id("\n\n"), x(" \n"), THINK_END, id("Hello")], reasoning: "", tokens: 0 },
    { model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK], reply: [id("\n\n"), id("a"), id("\n\n"), THINK_END, id("Hello")], reasoning: "a\n", tokens: 2 },
    // Qwen3.5's generation prompt ends `<think>\n`.
    { model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK, id("\n\n")], reply: [x(" \n"), THINK_END, id("Hello")], reasoning: "", tokens: 0 }
  ]
  try {
    for (const c of cases)
      for (const budget of [undefined, 20])
        for (const path of PATHS)
          for (const speculative of [false, true]) {
            const label = `${c.model} ${JSON.stringify(c.reply.map((t) => TEXT[t]))} budget ${budget}, ${path.label}, speculative ${speculative}`
            const s = scripted([], { ranked: [...c.reply.map((t) => [t, id("b")]), [EOS]], prompt: [...c.prompt, ...c.reply, ...c.prompt], drafting: speculative })
            await s.generate(request({ model: c.model, thinking: true, ...(budget !== undefined && { thinkingBudgetTokens: budget }), speculative, ...path.extra }))
            assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
            assert.equal(read(c.model === LFM2_MODEL ? "lfm2" : "lfm3", s.messages), c.reasoning, `${label}: reasoning`)
            assert.equal(done(s.messages).stats.thinkingTokens ?? 0, c.tokens, `${label}: thinking tokens`)
          }
  } finally {
    extra.forEach((_, i) => { delete TEXT[FREE + i] })
  }
})

test("a reply that ends in an unfinished character, or one a tag token follows: its tokens with bytes are the thought's \"\uFFFD\", a control token with no text among them isn't, nor is the tag; LFM2, LFM3 and Qwen3.5's prompt, on every sampling path, speculative or not", async () => {
  // (A character's first byte alone, 0xF0: the decoder shows "\uFFFD" for it at the reply's end, three bytes for one.)
  const F0 = 10 + words.length
  BYTES[F0] = Uint8Array.of(0xf0)
  try {
    for (const c of [
      { model: LFM2_MODEL, prompt: [2, 20, 21], opens: [THINK] },
      { model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK], opens: [] },
      { model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK, id("\n\n")], opens: [] }
    ])
      for (const reply of [[F0], [2, F0], [id("a"), 2, F0], [id("a"), F0, 8], [F0, THINK_END], [id("a"), F0, 2, THINK_END]])
        for (const path of PATHS)
          for (const speculative of [false, true]) {
            const label = `${c.model} prompt ${c.prompt} reply ${reply}, ${path.label}, speculative ${speculative}`
            const all = [...c.opens, ...reply]
            const s = scripted([], { ranked: [...all.map((t) => [t]), [EOS]], prompt: [...c.prompt, ...all, ...c.prompt], drafting: speculative })
            await s.generate(request({ model: c.model, thinking: true, maxTokens: all.length, speculative, ...path.extra }))
            assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
            assert.equal(done(s.messages).stats.thinkingTokens, reply.filter((t) => t !== 2 && t !== 8 && t !== THINK_END).length, label)
          }
  } finally {
    delete BYTES[F0]
  }
})

test("property: a thought of characters of one to four bytes, whitespace and none, the start of one at its end, split into tokens at any byte (a character across tokens too), control tokens with no text among them, closed or not: the thinking tokens are the tokens with bytes in the thought the reader shows, past the XML format's left-out whitespace too; LFM2, LFM3 and Qwen3.5's prompt, budget or none, on every sampling path, speculative or not", async () => {
  const random = seededUniforms(23)
  const FREE = 10 + words.length
  const segments = ["a", "😊", "é", "€", " ", "\n", "b c", " 😊", "😊\n"]
  const utf8 = new TextEncoder()
  const formats = [
    { name: "LFM2", model: LFM2_MODEL, reader: "lfm2" as const, prompt: [2, 20, 21], opens: [THINK] },
    { name: "LFM3", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, THINK], opens: [] },
    { name: "Qwen3.5's prompt", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, THINK, id("\n\n")], opens: [] }
  ]
  for (let run = 0; run < 180; run++) {
    let n = 0
    const r = () => random(run * 4096 + n++)
    const pick = <T>(xs: readonly T[]) => xs[Math.floor(r() * 0.999999 * xs.length)]!
    const format = formats[run % formats.length]!
    const thought = Array.from({ length: Math.floor(r() * 5) }, () => pick(segments)).join("")
    const closed = r() < 0.7
    const budget = r() < 0.5 ? undefined : 50
    // Sometimes the start of a character only at the thought's end (the decoder shows it as "\uFFFD"), a tag or
    // the reply's end after it.
    const truncated = r() < 0.3 ? utf8.encode("😊").slice(0, 1 + Math.floor(r() * 3)) : new Uint8Array(0)
    const bytes = Uint8Array.from([...utf8.encode(thought), ...truncated])
    // The thought's bytes in tokens of 1 to 4 bytes, a token of its own for each run of bytes.
    const added: number[] = []
    const tokens: Array<{ id: number; from: number; to: number }> = []
    for (let at = 0; at < bytes.length;) {
      const len = Math.min(bytes.length - at, 1 + Math.floor(r() * 4))
      const piece = bytes.slice(at, at + len)
      let t = added.find((k) => BYTES[k]!.length === piece.length && BYTES[k]!.every((b, i) => b === piece[i]))
      if (t === undefined) {
        t = FREE + added.length
        assert.ok(t < 64, "the scripted vocabulary has room")
        BYTES[t] = piece
        added.push(t)
      }
      tokens.push({ id: t, from: at, to: at + len })
      at += len
    }
    const controls: Record<number, number> = {}
    for (const t of tokens) if (r() < 0.25) controls[t.from] = pick([2, 8])
    const path = PATHS[run % PATHS.length]!
    const speculative = run % 2 === 0
    const label = `run ${run}: ${format.name} controls ${JSON.stringify(controls)} ${JSON.stringify(thought)} in ${JSON.stringify(tokens.map((t) => [t.from, t.to]))} truncated ${Array.from(truncated)} closed ${closed} budget ${budget} ${path.label} speculative ${speculative}`
    try {
      // (Control tokens with no text, ids 2 and 8, here and there in the thought: none of its tokens.)
      const beforeClose = r() < 0.3 ? [pick([2, 8])] : []
      const reply = [...format.opens, ...tokens.flatMap((t) => (controls[t.from] !== undefined ? [controls[t.from]!, t.id] : [t.id])), ...(closed ? [...beforeClose, THINK_END, id("Hello")] : [])]
      const s = scripted([], { ranked: [...reply.map((t) => [t]), [EOS]], prompt: [...format.prompt, ...reply, ...format.prompt], drafting: speculative })
      await s.generate(request({ model: format.model, thinking: true, ...(budget !== undefined && { thinkingBudgetTokens: budget }), speculative, ...path.extra }))
      assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
      // The thought the reader shows: LFM2's as written; the XML format's past whitespace after <think> and one
      // newline before </think>. Whitespace alone is none.
      const shownOf = (text: string) => {
        let from = 0
        let to = text.length
        if (format.reader === "lfm3") {
          if (closed && text.endsWith("\n")) to--
          while (from < to && /\s/.test(text[from]!)) from++
        }
        return { from, to, shown: text.slice(from, to).trim() ? text.slice(from, to) : "" }
      }
      const { from, to, shown } = shownOf(thought + (truncated.length ? "\uFFFD" : ""))
      const reader = createReplyReader({ format: format.reader, parseTools: false, streamToolCalls: false })
      const deltas = s.messages.flatMap((m) => (m.type === "token" ? reader.push(m.text, m.special) : []))
      const all = [...deltas, ...reader.finish({ finishReason: "stop" }).deltas]
      assert.equal(all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""), shown, `${label}: reasoning`)
      // Its bytes, and the tokens with any of them.
      const b0 = utf8.encode(thought.slice(0, from)).length
      const b1 = to > thought.length ? bytes.length : utf8.encode(thought.slice(0, to)).length
      const expected = shown ? tokens.filter((t) => t.from < b1 && t.to > b0).length : 0
      assert.equal(done(s.messages).stats.thinkingTokens ?? 0, expected, `${label}: thinking tokens`)
    } finally {
      for (const t of added) delete BYTES[t]
    }
  }
})

test("LFM2's answer text that only looks like a tag's start is posted as the stop filter cuts it: the reader reads <think> only at the reply's start and </think> only in a thought; on every sampling path, speculative or not", async () => {
  for (const c of [
    { reply: [id("Hello"), id("</"), id("a"), id(">")], stop: "/", posted: "Hello<" },
    { reply: [id("Hello"), id("<"), id("thi"), id("nk>")], stop: "hi", posted: "Hello<t" },
    { reply: [id("Hello"), id("</thi"), id("nk>")], stop: "/thin", posted: "Hello<" },
    // In a thought, a close cut by a stop sequence is no piece of the reply; past it, a second one is text.
    { reply: [THINK, id("a"), id("</thi"), id("nk>")], stop: "/thin", posted: "<think>a" },
    { reply: [THINK, id("a"), THINK_END, id("Hello"), id("</thi"), id("nk>")], stop: "o</thin", posted: "<think>a</think>Hell" },
    // The tag as one token, in the answer: text to the reader as when it's spelled.
    { reply: [id("Hello"), THINK_END], stop: "ink", posted: "Hello</th" },
    { reply: [id("Hello"), id("</thi"), id("nk>")], stop: "ink", posted: "Hello</th" },
    { reply: [THINK, id("a"), THINK_END, id("Hello"), THINK_END], stop: "ink>H", posted: "<think>a" },
    { reply: [THINK, id("a"), THINK_END, id("Hello"), THINK_END], stop: "o</thi", posted: "<think>a</think>Hell" }
  ])
    for (const path of PATHS)
      for (const speculative of [false, true]) {
        const label = `${JSON.stringify(c.reply.map((t) => TEXT[t]))} stop ${JSON.stringify(c.stop)}, ${path.label}, speculative ${speculative}`
        const s = scripted([], { ranked: [...c.reply.map((t) => [t]), [EOS]], prompt: [2, 20, 21, ...c.reply, 2, 20, 21], drafting: speculative })
        await s.generate(request({ model: LFM2_MODEL, thinking: true, stop: [c.stop], speculative, ...path.extra }))
        assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
        assert.equal(text(s.messages), c.posted, label)
      }
})

test("LFM2's call markers are cut by a stop sequence only where its reader reads them: the opening one in the answer where calls are read; a closing one with no call open is text; on every sampling path, speculative or not", async () => {
  const FREE = 10 + words.length
  const extra = ["<|tool_call_start|>", "<|tool_call_end|>"]
  extra.forEach((w, i) => { TEXT[FREE + i] = w })
  const x = (w: string) => FREE + extra.indexOf(w)
  try {
    for (const c of [
      { reply: [id("Hello"), x("<|tool_call_end|>")], stop: "call_end", tools: true, posted: "Hello<|tool_" },
      { reply: [id("Hello"), x("<|tool_call_end|>")], stop: "call_end", tools: false, posted: "Hello<|tool_" },
      { reply: [id("Hello"), x("<|tool_call_start|>")], stop: "call_start", tools: true, posted: "Hello" },
      { reply: [id("Hello"), x("<|tool_call_start|>")], stop: "call_start", tools: false, posted: "Hello<|tool_" }
    ])
      for (const path of PATHS)
        for (const speculative of [false, true]) {
          const label = `${JSON.stringify(c.reply.map((t) => TEXT[t]))} stop ${JSON.stringify(c.stop)} tools ${c.tools}, ${path.label}, speculative ${speculative}`
          const s = scripted([], { ranked: [...c.reply.map((t) => [t]), [EOS]], prompt: [2, 20, 21, ...c.reply, 2, 20, 21], drafting: speculative })
          await s.generate(request({ model: LFM2_MODEL, thinking: undefined, stop: [c.stop], ...(c.tools && { tools: [weather] }), speculative, ...path.extra }))
          assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
          assert.equal(text(s.messages), c.posted, label)
        }
  } finally {
    extra.forEach((_, i) => { delete TEXT[FREE + i] })
  }
})

test("the XML format's tag tokens are cut by a stop sequence only where its reader reads them as tags: <think> first, the close of that thought, a thought's tag in the answer (left out of it), call markers in the answer where calls are read; elsewhere they're text; on every sampling path, speculative or not", async () => {
  for (const c of [
    // A </think> or <think> token in the answer is a tag the reader leaves out of it: no stop leaves a piece of it.
    { reply: [id("Hello"), THINK_END], stop: "ink", tools: false, posted: "Hello" },
    { reply: [id("Hello"), THINK], stop: "ink", tools: false, posted: "Hello" },
    // The thought's own tags are tags.
    { reply: [THINK, id("a"), THINK_END, id("Hello")], stop: "ink>H", tools: false, posted: "<think>a" },
    { reply: [THINK, id("a"), THINK_END, id("Hello")], stop: "hin", tools: false, posted: "" },
    // A call marker is a tag where calls are read, text where they aren't.
    { reply: [id("Hello"), TOOL_CALL], stop: "ool", tools: true, posted: "Hello" },
    { reply: [id("Hello"), TOOL_CALL], stop: "ool", tools: false, posted: "Hello<t" },
    // A call's closing marker with no call open is the answer's text, tools or none.
    { reply: [id("Hello"), TOOL_CALL_END], stop: "call>", tools: true, posted: "Hello</tool_" },
    { reply: [id("Hello"), TOOL_CALL_END], stop: "call>", tools: false, posted: "Hello</tool_" }
  ])
    for (const path of PATHS)
      for (const speculative of [false, true]) {
        const label = `${JSON.stringify(c.reply.map((t) => TEXT[t]))} stop ${JSON.stringify(c.stop)} tools ${c.tools}, ${path.label}, speculative ${speculative}`
        const s = scripted([], { ranked: [...c.reply.map((t) => [t]), [EOS]], prompt: [2, 20, 21, ...c.reply, 2, 20, 21], drafting: speculative })
        await s.generate(request({ thinking: undefined, stop: [c.stop], ...(c.tools && { tools: [weather] }), speculative, ...path.extra }))
        assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
        assert.equal(text(s.messages), c.posted, label)
      }
})

test("a token with no text in a thought (a control token) is none of its tokens: LFM2, LFM3 and Qwen3.5's prompt, budget or none, on every sampling path, speculative or not", async () => {
  // (Ids 2 and 8 are control tokens of the scripted vocabulary with no text.)
  for (const c of [
    { model: LFM2_MODEL, prompt: [2, 20, 21], opens: [THINK] },
    { model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK], opens: [] },
    { model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK, id("\n\n")], opens: [] }
  ])
    for (const budget of [undefined, 20])
      for (const path of PATHS)
        for (const speculative of [false, true]) {
          const label = `${c.model} prompt ${c.prompt} budget ${budget}, ${path.label}, speculative ${speculative}`
          const reply = [...c.opens, id("a"), 2, id("b"), 8, THINK_END, id("Hello")]
          const s = scripted([], { ranked: [...reply.map((t) => [t]), [EOS]], prompt: [...c.prompt, ...reply, ...c.prompt], drafting: speculative })
          await s.generate(request({ model: c.model, thinking: true, ...(budget !== undefined && { thinkingBudgetTokens: budget }), speculative, ...path.extra }))
          assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
          assert.equal(done(s.messages).stats.thinkingTokens, 2, label)
        }
})

test("a long reply's work per token stays the same however long it gets: LFM2, LFM3 and Qwen3.5's prompt, stop sequences or none, a budget or none, a thought opening with a long run of whitespace", async () => {
  // (A reply four times as long takes about four times as long, nowhere near sixteen: nothing looks at the whole reply
  // per token. Each is timed twice, the faster kept.)
  const formats = [
    { name: "LFM2", model: LFM2_MODEL, prompt: [2, 20, 21], opens: [THINK] },
    { name: "LFM3", model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK], opens: [] },
    { name: "Qwen3.5's prompt", model: "LiquidAI/LFM3-1.7B-GGUF", prompt: [2, 20, THINK, id("\n\n")], opens: [] }
  ]
  const time = async (format: (typeof formats)[number], n: number, stops: boolean, budget: boolean, blank = false) => {
    const half = n / 2
    // (blank: a thought that opens with a long run of whitespace, held until text shows it isn't all there is.)
    const thought = (i: number) => (blank ? (i < half - 1 ? id("\n\n") : id("a")) : i % 3 === 2 ? id("<") : i % 2 ? id(" hm") : id("a"))
    const reply = [...format.opens, ...Array.from({ length: half }, (_, i) => thought(i)), THINK_END,
      ...Array.from({ length: half }, (_, i) => (i % 3 === 2 ? id("</") : i % 2 ? id(" world") : id("Hello")))]
    let best = Infinity
    for (let k = 0; k < 2; k++) {
      const s = scripted([], { ranked: [...reply.map((t) => [t]), [EOS]], prompt: format.prompt, contextLength: 65_536 })
      const at = performance.now()
      await s.generate(request({ model: format.model, thinking: true, maxTokens: reply.length + 2, ...(stops && { stop: ["</x", "zz"] }), ...(budget && { thinkingBudgetTokens: half + 10 }) }))
      best = Math.min(best, performance.now() - at)
      assert.equal(s.messages.find((m) => m.type === "error"), undefined, format.name)
      assert.equal(done(s.messages).stats.outputTokens, reply.length + 1, `${format.name}: the whole reply`)
    }
    return best
  }
  for (const format of formats)
    for (const stops of [false, true])
      for (const budget of [false, true]) {
        const short = await time(format, 12_500, stops, budget)
        const long = await time(format, 50_000, stops, budget)
        assert.ok(long / short < 9, `${format.name} stops ${stops} budget ${budget}: ${short.toFixed(0)} ms for 12,500 tokens, ${long.toFixed(0)} ms for 50,000`)
      }
  for (const format of formats) {
    const short = await time(format, 12_500, false, false, true)
    const long = await time(format, 50_000, false, false, true)
    assert.ok(long / short < 9, `${format.name}, a thought opening with whitespace: ${short.toFixed(0)} ms for 12,500 tokens, ${long.toFixed(0)} ms for 50,000`)
  }
})

test("property: the budget is in a thought exactly while the page's reader is, and past it exactly when the reader is, at every token (LFM2 and LFM3 opening their own thought or given one, a prompt that closed it, Qwen3.5's prompt; tags as special tokens or text in any bytes, in place or out of it; characters split across tokens; control tokens; thinking off or a budget), on every sampling path, speculative or not", async () => {
  const random = seededUniforms(41)
  const formats = [
    { name: "LFM2", model: LFM2_MODEL, reader: "lfm2" as const, prompt: [2, 20, 21] },
    { name: "LFM2 given a thought", model: LFM2_MODEL, reader: "lfm2" as const, prompt: [2, 20, THINK] },
    { name: "LFM2 after a closed thought", model: LFM2_MODEL, reader: "lfm2" as const, prompt: [2, 20, THINK, THINK_END] },
    { name: "LFM3", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, THINK] },
    { name: "LFM3 opening its own thought", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, 21] },
    { name: "LFM3 after a closed thought", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, THINK, THINK_END] },
    { name: "Qwen3.5's prompt", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, THINK, id("\n\n")] }
  ]
  const texts = ["a", " b", "\n", " ", "<", "</", "<think>", "</think>", "<tool_call>", "é", "😊"]
  const utf8 = new TextEncoder()
  const FREE = 10 + words.length
  let skipped = 0
  for (let run = 0; run < 420; run++) {
    let n = 0
    const r = () => random(run * 4096 + n++)
    const pick = <T>(xs: readonly T[]) => xs[Math.floor(r() * 0.999999 * xs.length)]!
    const format = formats[run % formats.length]!
    const thinking = r() >= 0.25
    const limit = Math.floor(r() * 5)
    const parts = [
      ...(r() < 0.6 ? [pick(["<think>", THINK] as const)] : []),
      ...Array.from({ length: Math.floor(r() * 5) }, () => pick([...texts, 2, 8] as const)),
      ...(r() < 0.7 ? [pick(["</think>", THINK_END, TOOL_CALL] as const)] : []),
      ...Array.from({ length: Math.floor(r() * 4) }, () => pick([...texts, THINK, THINK_END, 8] as const))
    ]
    // Text in tokens of 1 to 4 bytes (a character's bytes split among them, a tag's too); special and control tokens alone.
    const added: number[] = []
    const reply: number[] = []
    let full = true
    let pending: number[] = []
    const flushText = () => {
      for (let at = 0; at < pending.length;) {
        const piece = Uint8Array.from(pending.slice(at, at + 1 + Math.floor(r() * 4)))
        let t = added.find((k) => BYTES[k]!.length === piece.length && BYTES[k]!.every((b, i) => b === piece[i]))
        if (t === undefined) {
          t = FREE + added.length
          if (t >= 64) full = false
          BYTES[t] = piece
          added.push(t)
        }
        reply.push(t)
        at += piece.length
      }
      pending = []
    }
    for (const part of parts) {
      if (typeof part === "number") {
        flushText()
        reply.push(part)
      } else pending.push(...utf8.encode(part))
    }
    flushText()
    reply.push(id("Hello"))
    const path = PATHS[run % PATHS.length]!
    const speculative = run % 2 === 0
    const label = `run ${run}: ${format.name} ${JSON.stringify(parts)} in ${JSON.stringify(reply.map((t) => TEXT[t] ?? Array.from(BYTES[t] ?? [])))} thinking ${thinking} budget ${limit} ${path.label} speculative ${speculative}`
    try {
      if (!full) {
        skipped++
        continue
      }
      // Each position: the planned token, else (refused) a plain word.
      const s = withMessage(scripted([], { ranked: [...reply.map((t) => [t, id("b")]), [EOS]], prompt: [...format.prompt, ...reply, ...format.prompt], drafting: speculative }))
      // Half the runs: a decoder as the tokenizer's (tokenizer.ts), which shows bytes no character continues as
      // "\uFFFD" as soon as text comes after them, not at the next special token.
      if (run % 4 >= 2) s.model.tokenizer.createStreamDecoder = () => {
        let ids: number[] = []
        let shown = ""
        const bytesOf = (t: number) => BYTES[t] ?? utf8.encode(TEXT[t] ?? "")
        const pushPiece = (t: number): { text: string; special?: string } => {
          ids.push(t)
          const all = new TextDecoder().decode(Uint8Array.from(ids.flatMap((k) => [...bytesOf(k)])))
          if (all.length <= shown.length || all.endsWith("\uFFFD")) return { text: "" }
          const text = all.slice(shown.length)
          shown = all
          const special = t < 10 ? TEXT[t] : undefined
          return special !== undefined && text.endsWith(special) ? { text, special } : { text }
        }
        return { push: (t: number) => pushPiece(t).text, pushPiece, flush: () => "" }
      }
      await s.generate(request({ model: format.model, thinking, ...(thinking && { thinkingBudgetTokens: limit, thinkingBudgetMessage: " more" }), speculative, ...path.extra }))
      assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
      // The page's reader reads the reply's text as a decoder shows it, token by token (a thought the template
      // opened is announced first): after each, whether it's in a thought, or past one.
      const reader = createThinkingSplitter({ format: format.reader })
      const opened = format.prompt.lastIndexOf(THINK) > format.prompt.lastIndexOf(THINK_END)
      if (opened) reader.push("<think>", [0])
      // (The worker's own stream decoder, which shows a character's bytes once the last of them comes.)
      const decoder = s.model.tokenizer.createStreamDecoder()
      const closedByPrompt = format.prompt.at(-1) === THINK_END
      for (const [i, step] of s.budgetSteps.entries()) {
        const t = step.token
        const { text: piece, special } = t === EOS ? { text: "" } : decoder.pushPiece(t)
        reader.push(piece, special !== undefined ? [piece.length - special.length] : [])
        const where = `${label}: after token ${i} (${JSON.stringify(piece)}, of ${JSON.stringify(s.budgetSteps.map((x) => TEXT[x.token] ?? Array.from(BYTES[x.token] ?? [])))}) the budget is ${step.state}, the reader ${reader.state}`
        assert.equal(["counting", "waiting", "forcing"].includes(step.state), reader.state === "thinking", where)
        // (A thought the prompt closed has ended before the reply's text decides anything.)
        assert.equal(step.state === "done", reader.state === "answer" || (closedByPrompt && reader.state === "start"), where)
      }
    } finally {
      for (const t of added) delete BYTES[t]
    }
  }
  assert.ok(skipped < 60, `${skipped} runs skipped for room in the scripted vocabulary`)
})

test("property: a stop sequence cut from any reply (LFM2, LFM3, Qwen3.5's prompt; tools read or not; thought, answer and calls; tags as tokens or text, in place or out of it) posts the text the stop filter cuts, ending only where the page's reader, reading the whole reply, has no tag or marker it reads (nor one it waits on); and what the reader then shows is the start of what it shows of the whole reply", async () => {
  const random = seededUniforms(31)
  const FREE = 10 + words.length
  const formats = [
    { name: "LFM2", model: LFM2_MODEL, reader: "lfm2" as const, prompt: [2, 20, 21], opens: true },
    { name: "LFM3", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, THINK], opens: false },
    { name: "LFM3 opening its own thought", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, 21], opens: true },
    { name: "Qwen3.5's prompt", model: "LiquidAI/LFM3-1.7B-GGUF", reader: "lfm3" as const, prompt: [2, 20, THINK, id("\n\n")], opens: false }
  ]
  const texts = ["a", " b", "\n", "<", "</", "<th", "</thi", "<think", "</think>", "<think>", "<tool_c", "</tool_call>", "<tool_call>", "<|tool_call_start|>", "<|tool_call_end|>", "<|tool_", "call>", "x"]
  const tokensOf = (format: (typeof formats)[number]) => [
    ...(format.opens ? [pick2(["<think>", THINK])] : []),
    ...Array.from({ length: Math.floor(rr() * 3) }, () => pick2(texts)),
    ...(rr() < 0.8 ? [pick2(["</think>", THINK_END])] : []),
    ...Array.from({ length: Math.floor(rr() * 4) }, () => pick2([...texts, THINK, THINK_END, TOOL_CALL, TOOL_CALL_END]))
  ]
  let run = 0
  let n = 0
  const rr = () => random(run * 4096 + n++)
  const pick2 = <T>(xs: readonly T[]) => xs[Math.floor(rr() * 0.999999 * xs.length)]!
  let skipped = 0
  for (; run < 300; run++) {
    n = 0
    const format = formats[run % formats.length]!
    const tools = rr() < 0.5
    const toolChoice = tools && rr() < 0.3 ? ("none" as const) : undefined
    // The reply: text split into tokens of 1 to 5 characters (each a token of this run's own), and special tokens.
    const added: number[] = []
    const tokenOf = (piece: string) => {
      const known = added.find((t) => TEXT[t] === piece)
      if (known !== undefined) return known
      // (Past the scripted vocabulary's room, the piece's characters one by one, tokens of their own.)
      const t = FREE + added.length
      if (t >= 64) return -1
      TEXT[t] = piece
      added.push(t)
      return t
    }
    const reply: number[] = []
    let roomless = false
    let pending = ""
    const flushText = () => {
      for (let at = 0; at < pending.length;) {
        const len = Math.min(pending.length - at, 1 + Math.floor(rr() * 8))
        reply.push(tokenOf(pending.slice(at, at + len)))
        if (reply[reply.length - 1] === -1) roomless = true
        at += len
      }
      pending = ""
    }
    for (const part of tokensOf(format)) {
      if (typeof part === "number") {
        flushText()
        reply.push(part)
      } else pending += part
    }
    flushText()
    if (!reply.length) reply.push(tokenOf("x"))
    if (roomless || reply.includes(-1)) {
      for (const t of added) delete TEXT[t]
      skipped++
      continue
    }
    const path = PATHS[run % PATHS.length]!
    const speculative = run % 2 === 0
    const generate = async (extra: Partial<Request>) => {
      const s = scripted([], { ranked: [...reply.map((t) => [t]), [EOS]], prompt: [...format.prompt, ...reply, ...format.prompt], drafting: speculative })
      await s.generate(request({ model: format.model, thinking: true, ...(tools && { tools: [weather] }), ...(toolChoice && { toolChoice }), speculative, ...path.extra, ...extra }))
      return s
    }
    let label = `run ${run}: ${format.name} ${JSON.stringify(reply.map((t) => TEXT[t]))} tools ${tools} ${toolChoice ?? "auto"} ${path.label} speculative ${speculative}`
    try {
      // The reply as written, and a stop sequence from it, most often one that starts inside a tag or marker.
      const first = await generate({}).catch(() => null)
      if (!first) {
        skipped++
        continue
      }
      const all = text(first.messages)
      if (all.length < 2) continue
      const marks = [...all.matchAll(/<\/?(think|tool_call)>|<\|tool_call_(start|end)\|>/g)]
      const mark = marks.length && rr() < 0.7 ? marks[Math.floor(rr() * 0.999999 * marks.length)]! : undefined
      const from = mark ? mark.index + 1 + Math.floor(rr() * 0.999999 * (mark[0].length - 1)) : Math.floor(rr() * 0.999999 * (all.length - 1))
      const stop = all.slice(from, from + 1 + Math.floor(rr() * 5))
      label += ` stop ${JSON.stringify(stop)}`
      const s = await generate({ stop: [stop] })
      assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
      const posted = text(s.messages)
      // The page's reader on the whole reply as written (to the stop sequence's end and its token's): where the text
      // can end. (Its special tokens' text where the first run's posts said.)
      const cut = all.indexOf(stop)
      const specials: number[] = []
      let at = 0
      for (const m of first.messages) if (m.type === "token") { for (const t of m.special ?? []) specials.push(at + t); at += m.text.length }
      const options = { format: format.reader, parseTools: tools && toolChoice !== "none", streamToolCalls: false, tools: [weather] }
      const whole = createReplyReader(options)
      // (What the second run wrote: to the end of the token the stop sequence ends in.)
      // (A thought the template opened is announced first.)
      const lead = format.opens ? "" : "<think>"
      let end = lead.length
      const ends = reply.map((t) => (end += (TEXT[t] ?? "").length))
      // (A call the grammar holds to its tool's arguments is written past the plan, or refused: such runs are left out.)
      if (first.messages.some((m) => m.type === "error") || lead + reply.map((t) => TEXT[t] ?? "").join("") !== all) {
        skipped++
        continue
      }
      const written = all.slice(0, ends.find((e) => e >= cut + stop.length))
      whole.push(written, specials.filter((t) => t < written.length))
      assert.equal(posted, all.slice(0, whole.outside(cut)), `${label}: posted`)
      // What the reader shows of the posted text is the start of what it shows of the whole reply (but whitespace it
      // leaves out before a tag that didn't come).
      const show = (text: string) => {
        const r = createReplyReader(options)
        const deltas = [...r.push(text, specials.filter((t) => t < text.length)), ...r.finish({ finishReason: "stop" }).deltas]
        return {
          reasoning: deltas.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""),
          content: deltas.map((d) => ("content" in d ? d.content : "")).join("")
        }
      }
      const part = show(posted)
      const full = show(all)
      assert.ok(full.reasoning.startsWith(part.reasoning.trimEnd()), `${label}: reasoning ${JSON.stringify(part.reasoning)} of ${JSON.stringify(full.reasoning)} posted ${JSON.stringify(posted)} all ${JSON.stringify(all)}`)
      assert.ok(full.content.startsWith(part.content.trimEnd()), `${label}: content ${JSON.stringify(part.content)} of ${JSON.stringify(full.content)}`)
    } finally {
      for (const t of added) delete TEXT[t]
    }
  }
  assert.ok(skipped < 60, `${skipped} runs left out`)
})

test("property: LFM2's tags written at any token splits (one token spanning two tags too), a thought of text, whitespace alone or nothing, thinking off or a budget, a thought begun in the prompt or not, message or none, the reply ended anywhere (mid-tag too) by its end, the output limit, a stop sequence or a cancel, on every sampling path, speculative or not: the thinking tokens counted are the tokens of the thought the reader streams, with the prompt's within the budget; reasoning holds no part of a tag but an unfinished close at its end; nothing forced lands in a tag or after the close; thinking off streams no reasoning", async () => {
  const random = seededUniforms(11)
  const FREE = 10 + words.length
  // (Whitespace alone, or nothing, is no thought to the reader: none shown, none counted.)
  const thoughts = ["ab", " c", "d.", "b c", "", " ", "\n", " \n "]
  // (Answers with text that looks like a tag's start, or a whole tag: past the thought, the reader reads it as text.)
  const answers = ["Hello", " world", "{\"x\"}", "a<b", "x</y>", "Hi <th", "a</thi", "x<think", "</think>z"]
  for (let run = 0; run < 240; run++) {
    let n = 0
    const r = () => random(run * 4096 + n++)
    const pick = <T>(xs: readonly T[]) => xs[Math.floor(r() * 0.999999 * xs.length)]!
    const thinking = r() < 0.3 ? false : true
    const limit = thinking ? Math.floor(r() * 5) : 0
    const message = thinking && r() < 0.5 ? " more" : undefined
    // A thought the prompt began (a continued message's reasoning): 0 to `limit` of its tokens there, as llama.cpp
    // counts them against the budget.
    const continued = thinking && r() < 0.4
    const prefilled = continued ? Math.floor(r() * 0.999999 * (limit + 1)) : 0
    // What the model means to write: a thought in tags (opened by the prompt, if it began it), then an answer, split
    // into pieces of 2 to 5 characters (a tag split anywhere, text before or after it in its tokens).
    const thought = Array.from({ length: 1 + Math.floor(r() * 2) }, () => pick(thoughts)).join("")
    const plan = `${continued ? "" : "<think>"}${thought}</think>${pick(answers)}`
    // Sometimes a token spans the end of one tag and the start of the next, as LFM2's `></` does in `<think></think>`.
    const spanning = plan.indexOf("></")
    const pieces: string[] = []
    for (let at = 0; at < plan.length;) {
      const len = spanning >= 0 && at <= spanning && r() < 0.5 ? (at === spanning ? 3 : spanning - at) : Math.min(plan.length - at, 2 + Math.floor(r() * 4))
      pieces.push(plan.slice(at, at + len))
      at += len
    }
    // Each piece a token of this run's own, so a token the budget forced (the message's, the close's, the rest of a
    // close as words) is told from the model's by its id.
    const added: number[] = []
    const tokenOf = (piece: string) => {
      const known = added.find((t) => TEXT[t] === piece)
      if (known !== undefined) return known
      const t = FREE + added.length
      assert.ok(t < 64, "the scripted vocabulary has room")
      TEXT[t] = piece
      added.push(t)
      return t
    }
    const planned = pieces.map(tokenOf)
    const forced = (t: number) => t < FREE && t !== id("b")
    // How the reply ends: its plan's end, the end of generation or the output limit somewhere in it, a stop sequence
    // from its text, or a cancel after some of its tokens.
    const chosen = pick(["plan", "eos", "length", "stop", "cancel"] as const)
    const at = Math.floor(r() * 0.999999 * planned.length)
    const stopAt = r()
    const stopLength = 2 + Math.floor(r() * 4)
    const inTag = r() < 0.6
    const ending = chosen
    const path = PATHS[run % PATHS.length]!
    const speculative = run % 2 === 0
    // Each position: the planned piece, else (refused) a plain word.
    const ranked = [...planned.map((t) => [t, id("b")]), [EOS]]
    if (ending === "eos") ranked.splice(at, 0, [EOS])
    const prompt = [2, 20, ...planned, 2, 20, ...(continued ? [THINK, ...Array<number>(prefilled).fill(id("a"))] : [21])]
    const chat = continued ? [{ role: "user" as const, content: "Hi" }, { role: "assistant" as const, content: "", reasoning_content: "a".repeat(prefilled) }] : undefined
    const run1 = async (extra: Partial<Request>, cancelAfter?: number) => {
      const s = cancellable(ranked, speculative, cancelAfter, prompt)
      await s.generate(request({
        model: LFM2_MODEL, thinking, ...(chat && { chat }), ...(thinking && { thinkingBudgetTokens: limit }), ...(message && { thinkingBudgetMessage: message }), speculative, ...path.extra, ...extra
      }))
      return s
    }
    // A stop sequence from the text the reply writes (forced tokens' too), most often one that starts inside a tag
    // and may end in the text after it.
    let stop = ""
    if (ending === "stop") {
      const first = await run1({})
      const written = (continued ? "<think>" : "") + first.written.map((t) => TEXT[t] ?? "").join("")
      const tags = [...written.matchAll(/<\/?think>/g)]
      const tag = tags.length && inTag ? tags[Math.floor(stopAt * 0.999999 * tags.length)]! : undefined
      const from = tag ? tag.index + 1 + Math.floor(stopAt * 97 % 1 * (tag[0].length - 1)) : Math.floor(stopAt * 0.999999 * Math.max(1, written.length - 1))
      stop = written.slice(from, from + stopLength) || "zz"
    }
    const label = `run ${run}: ${JSON.stringify(pieces)} thinking ${thinking} budget ${limit} prompt's thought ${continued ? prefilled : "none"} message ${JSON.stringify(message)} ending ${ending} ${ending === "stop" ? JSON.stringify(stop) : at} ${path.label} speculative ${speculative}`
    try {
      const s = await run1({ ...(ending === "length" && { maxTokens: at + 1 }), ...(ending === "stop" && { stop: [stop] }) }, ending === "cancel" ? at + 1 : undefined)
      assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
      const reply = s.written
      const { reasoning } = readLfm2(s.messages)
      const { stats } = done(s.messages)
      if (!thinking) assert.equal(reasoning, "", `${label}: thinking off`)
      // What the reader got (a thought the prompt began is announced first; a stop sequence and what's after it never
      // reach it), and its thought: from after a leading <think> to its </think>, or to the end, by characters.
      const base = continued ? "<think>".length : 0
      const posted = text(s.messages)
      const all = (continued ? "<think>" : "") + reply.map((t) => TEXT[t] ?? "").join("")
      assert.ok(all.startsWith(posted), `${label}: the reader's text is the reply's`)
      // A stop sequence never leaves a piece of a tag: the reader gets the text before a tag or after it.
      if (ending === "stop") {
        const tags = [...all.matchAll(/<\/?think>/g)].map((m) => [m.index, m.index + m[0].length])
        for (let k = Math.min(7, all.length); k > 0; k--)
          if (["<think>", "</think>"].some((tag) => tag.length > k && tag.startsWith(all.slice(-k)))) { tags.push([all.length - k, all.length + 1]); break }
        // (Tags the reader reads: <think> at the start, and the close of that thought.)
        const reads = tags.filter(([from]) => from === 0 ? all.startsWith("<think>") || "<think>".startsWith(all) : all.startsWith("<think>") && from === tags.find(([f]) => f! >= 7)?.[0])
        for (const [from, to] of reads) assert.ok(!(from! < posted.length && posted.length < to!), `${label}: ${JSON.stringify(posted)} of ${JSON.stringify(all)} ends in a tag ${from} ${to}`)
        // Past the thought, the stop sequence alone cuts the text.
        // (A reply that ends in an unfinished <think> may be its opening: no answer yet.)
        const thoughtEnd = all.startsWith("<think>") ? (reads.find(([f]) => f! >= 7)?.[1] ?? Infinity) : "<think>".startsWith(all) ? Infinity : 0
        const cut = all.indexOf(stop)
        if (cut >= thoughtEnd) assert.equal(posted, all.slice(0, cut), `${label}: the answer as the stop sequence cuts it`)
      }
      const opened = posted.startsWith("<think>")
      const closeAt = opened ? posted.indexOf("</think>", 7) : -1
      const span = opened ? [7, closeAt < 0 ? posted.length : closeAt] : [0, 0]
      const shown = posted.slice(span[0], span[1])
      if (opened) assert.equal(reasoning, shown.trim() ? shown : "", `${label}: the reader's thought`)
      // (A thought of whitespace alone the reader drops: none of its tokens count.)
      if (!shown.trim()) span[1] = span[0]
      // No part of a tag in the reasoning (the thoughts have no "<") but an unfinished close at its end, where the
      // reply ended in one; the message, where forced, ends the thought.
      let unfinished = 0
      if (closeAt < 0) for (let k = 7; k > 0; k--) if (reasoning.endsWith("</think>".slice(0, k))) { unfinished = k; break }
      assert.ok(!reasoning.slice(0, reasoning.length - unfinished).includes("<"), `${label}: part of a tag in the reasoning`)
      if (reasoning.includes(" more")) assert.ok(reasoning.slice(0, reasoning.length - unfinished).endsWith(" more"), `${label}: the message inside the thought`)
      // Each token with any of the thought's characters the reader got is the thought's; forced tokens aren't counted.
      let from = base
      let inThought = 0
      for (const t of reply) {
        const to = from + (TEXT[t] ?? "").length
        if (span[1] > span[0] && to > span[0] && from < span[1] && !forced(t)) inThought++
        from = to
      }
      assert.equal(stats.thinkingTokens, inThought, `${label}: thinking tokens`)
      if (thinking) assert.ok(prefilled + stats.thinkingTokens <= limit, `${label}: within the budget, the prompt's thought included`)
      // A budget that ran out forced the close (its `</think>`, or the rest of one begun in text): nothing forced follows it.
      if (stats.thinkingBudgetExhausted && closeAt >= 0) {
        let end = base
        const closer = reply.findIndex((t) => (end += (TEXT[t] ?? "").length) >= closeAt + 8)
        assert.ok(closer >= 0, `${label}: the thought closed`)
        assert.ok(!reply.slice(closer + 1).some((t) => t === THINK_END || t === id(" more")), `${label}: nothing forced after the close`)
      }
    } finally {
      for (const t of added) delete TEXT[t]
    }
  }
})

test("a continued thought's reasoning in the prompt spends the budget, as llama.cpp master's prefill counts it: LFM2 and the XML format, message or none, on every sampling path, speculative or not", async () => {
  // llama.cpp master feeds the generation prompt to its budget (common/sampling.cpp), and a continued message's
  // reasoning is in it (common/parsers/lfm2.cpp: generation_prompt = ... + THINK_START + reasoning_content): with
  // two of its tokens there, a budget of 3 forces the close after one more.
  const chat = [{ role: "user" as const, content: "Hi" }, { role: "assistant" as const, content: "", reasoning_content: "ab" }]
  for (const model of [LFM2_MODEL, "LiquidAI/LFM3-1.7B-GGUF"])
    for (const message of [undefined, " more"])
      for (const path of PATHS)
        for (const speculative of [false, true]) {
          const label = `${model}, message ${JSON.stringify(message)}, ${path.label}, speculative ${speculative}`
          const ranked = [[id("c")], [id("d")], [id("c")], [id("d")], [id("Hello")], [id(" world")]]
          const s = withMessage(scripted([], { ranked, prompt: [2, 20, 2, 20, THINK, id("a"), id("b")], drafting: speculative }))
          await s.generate(request({ model, chat, thinking: true, thinkingBudgetTokens: 3, ...(message && { thinkingBudgetMessage: message }), speculative, ...path.extra }))
          assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
          assert.equal(text(s.messages), `<think>c${message ?? ""}</think>cdHello world`.replace("cdHello", message ? "dHello" : "cdHello"), label)
          assert.equal(done(s.messages).stats.thinkingTokens, 1, label)
        }
})

test("LFM2's budget runs out while a </think> is partly written: the held start isn't the thought's, and the close is completed in text, not cut by the message; message or none, on every sampling path, speculative or not", async () => {
  // Budget 2: "a", then the close begun. With a larger budget the same tokens close the thought after one token.
  for (const begun of [["</"], ["</", "thi"], ["</thi"]])
    for (const limit of [2, 3, 8])
      for (const message of [undefined, " more"])
        for (const path of PATHS)
          for (const speculative of [false, true]) {
            const label = `${JSON.stringify(begun)}, budget ${limit}, message ${JSON.stringify(message)}, ${path.label}, speculative ${speculative}`
            const rest = spell("</think>".slice(begun.join("").length))!
            const ranked = [[THINK], [id("a")], ...begun.map((p) => [id(p)]), ...rest.map((t) => [t]), [id("Hello")], [id(" world")]]
            const s = withMessage(scripted([], { ranked, prompt: [2, 20, THINK, id("a"), ...begun.map(id), ...rest, id("Hello"), 2, 20, 21], drafting: speculative }))
            await s.generate(request({ model: LFM2_MODEL, thinking: true, thinkingBudgetTokens: limit, ...(message && { thinkingBudgetMessage: message }), speculative, ...path.extra }))
            assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
            assert.equal(text(s.messages), "<think>a</think>Hello world", label)
            assert.deepEqual(readLfm2(s.messages), { reasoning: "a", content: "Hello world" }, label)
            assert.equal(done(s.messages).stats.thinkingTokens, 1, label)
          }
})

/**
 * A scripted model whose reply is cancelled once `after` of its tokens are written (or never), and the tokens it
 * wrote, as its stream decoder got them (the last may never be read into the cache). (The cancel's hook is a logit
 * processor, so that reply reads every logit, as the CPU path does.)
 */
const cancellable = (ranked: Array<number[]>, drafting: boolean, after?: number, prompt?: number[]) => {
  const written: number[] = []
  const holder: { s?: ReturnType<typeof scripted> } = {}
  const processors = after === undefined ? undefined : new Map([[LFM2_MODEL, {
    processLogits: (l: Float32Array) => l, resetState() {}, processSampledToken(t: number) { if (t !== EOS && t !== END_OF_TEXT && written.length === after) holder.s!.stopped.add("r") }
  }]])
  const s = (holder.s = withMessage(scripted([], { ranked, drafting, ...(processors && { processors }), ...(prompt && { prompt }) })))
  const decoder = s.model.tokenizer.createStreamDecoder
  s.model.tokenizer.createStreamDecoder = () => {
    const d = decoder()
    return { ...d, pushPiece: (t: number) => { written.push(t); return d.pushPiece(t) } }
  }
  return Object.assign(s, { written })
}

test("LFM2's reply ending partway through a </think> written in text: the unfinished tag is the reader's reasoning, and its tokens count, at the output limit, the end of generation or a cancel; a stop sequence in the tag leaves none of it, budget or none, on every sampling path, speculative or not", async () => {
  // "a", "</", "think" and the reply ends: the reader flushes "a</think" as reasoning, three tokens of it.
  const thought = [[THINK], [id("a")], [id("</")], [id("think")]]
  const ends = [
    { how: "length", extra: { maxTokens: 4 }, after: [[id("Hello")]], reasoning: "a</think", tokens: 3 },
    { how: "end of generation", extra: {}, after: [[EOS]], reasoning: "a</think", tokens: 3 },
    // A stop sequence that never comes: the text it held back reaches the reader at the end.
    { how: "a stop sequence held back", extra: { stop: ["</thinker"] }, after: [[EOS]], reasoning: "a</think", tokens: 3 },
    // One that comes in the tag ("</th"): the reader has "a" alone, and "</" is no thought's token.
    { how: "a stop sequence", extra: { stop: ["</th"] }, after: [[id("Hello")]], reasoning: "a", tokens: 1 },
    // One that comes inside a token: no piece of a tag is posted, so the reader has "a" alone.
    { how: "a stop sequence mid-token", extra: { stop: ["/thi"] }, after: [[id("Hello")]], reasoning: "a", tokens: 1 },
    { how: "a cancel", cancel: 4, extra: {}, after: [[id("Hello")], [id(" world")]], reasoning: "a</think", tokens: 3 }
  ]
  for (const end of ends)
    for (const budget of [undefined, 20])
      for (const path of PATHS)
        for (const speculative of [false, true]) {
          const label = `${end.how}, budget ${budget}, ${path.label}, speculative ${speculative}`
          const s = cancellable([...thought, ...end.after], speculative, end.cancel)
          await s.generate(request({ model: LFM2_MODEL, thinking: true, ...(budget !== undefined && { thinkingBudgetTokens: budget }), speculative, ...path.extra, ...end.extra }))
          assert.equal(s.messages.find((m) => m.type === "error"), undefined, label)
          assert.equal(readLfm2(s.messages).reasoning, end.reasoning, label)
          assert.equal(done(s.messages).stats.thinkingTokens, end.tokens, label)
        }
})

test("the pipeline can stop and resume during a seeded reply without changing any picks", async () => {
  const a = id("a"), b = id("b")
  const sampling = { temperature: 1, top_k: 2, repetition_penalty: 1 }
  const run = async (pipeline: boolean) => {
    const s = scripted([], { candidates: [[a, b], [0, 0]] })
    const engine = s.model.engine
    const guesses: boolean[] = []
    const candidates = engine.candidates.bind(engine)
    engine.candidates = async (row, k, penalty, guess, presence, unmaskedToo) => {
      guesses.push(!!guess)
      engine.guessing = !!guess
      engine.guessedToken = guess ? a : -1
      const result = await candidates(row, k, penalty, guess, presence, unmaskedToo)
      if (guesses.length > 40) result.logits[1] = -Infinity
      return result
    }
    engine.dropGuess = engine.keepGuess = () => { engine.guessing = false }
    const pick = engine.pick.bind(engine)
    engine.pick = async (row, rows, k, penalty, seen, guess, row0, presence, both) => {
      if (rows === 1) return [await engine.candidates(row, k, penalty, guess, presence, both)]
      return pick(row, rows, k, penalty, seen, guess, row0, presence, both)
    }
    await s.generate(request({ sampling, seed: 133, maxTokens: 96, pipeline }))
    return { answer: text(s.messages), guesses }
  }
  const normal = await run(false)
  const adaptive = await run(true)
  assert.equal(adaptive.answer, normal.answer)
  assert.equal(adaptive.guesses[0], true)
  assert.ok(adaptive.guesses.slice(8, 40).includes(false))
  assert.ok(adaptive.guesses.slice(80, 90).every(Boolean))
})

test("a sampled miss keeps the measured read-ahead limit on the next single-token guess", async (t) => {
  const a = id("a"), b = id("b")
  const s = scripted([], { candidates: [[a, b], [0, -Infinity]] })
  const engine = s.model.engine
  let clock = 0, draws = 0
  t.mock.method(performance, "now", () => clock)
  const candidates = engine.candidates.bind(engine)
  const limits: Array<number | undefined> = []
  engine.candidates = async (row, k, penalty, guess, presence, both) => {
    clock += 25
    draws++
    engine.guessing = !!guess
    // Five timed hits have established a 4 ms limit. Miss twice in a row.
    engine.guessedToken = draws === 7 || draws === 8 ? b : a
    return candidates(row, k, penalty, guess, presence, both)
  }
  engine.dropGuess = engine.keepGuess = () => { engine.guessing = false }
  engine.pick = async (row, rows, k, penalty, _seen, guess, _row0, presence, both, fraction) => {
    assert.equal(rows, 1)
    assert.equal(guess, true)
    limits.push(fraction)
    return [await engine.candidates(row, k, penalty, guess, presence, both, fraction)]
  }
  await s.generate(request({
    sampling: { temperature: 0.1, top_k: 2, repetition_penalty: 1 },
    seed: 133, maxTokens: 14, pipeline: true, speculative: false
  }))
  assert.deepEqual(limits, [4 / 25, 4 / 25])
})
