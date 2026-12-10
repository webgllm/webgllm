/*
 * Numbers held to their bounds as they are written.
 *
 * llguidance 0.2.1 doesn't prune minimum, maximum, exclusiveMinimum,
 * exclusiveMaximum or multipleOf while a value is generated (see
 * prunableSchema in index.ts), so the masks run without them and the full
 * schema only checks the number once it has ended. A model was free to
 * write a number no bound allows: LFM3, asked to "remove all the cards", wrote
 * `"quantity": 0,` against `minimum: 1`, and the call failed with
 * "schema-mismatch" at the comma, every time it was asked again.
 *
 * So the document walker (fixed-strings.ts) follows a number the schema
 * bounds as it's written, and takes out of the mask any token after which no
 * number the bounds allow can be reached: `0` there, and `-`. A number is
 * ended (the byte after it) only inside its bounds. A value that is still
 * possible always keeps a token: every digit has one of its own (see
 * fixedStringTokens). Like llama.cpp's grammar for an integer's bounds, a
 * bounded number is written plainly: an optional minus, digits, and for a
 * `number` a fraction; no exponent. Integers are held to an integer
 * multipleOf too; a `number`'s multipleOf is left to the full schema.
 */

/** A number's bounds, as exact decimals (see Decimal). */
export type NumberBounds = {
  integer: boolean
  min?: Decimal
  minExclusive: boolean
  max?: Decimal
  maxExclusive: boolean
  /** For an integer: a positive whole multipleOf. */
  step?: bigint
}

/** n / 10^scale, exact. */
type Decimal = { n: bigint; scale: number }

const isRecord = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value)

/** A finite JSON number's exact decimal value (String() writes the shortest one, maybe with an exponent). */
function decimal(value: number): Decimal | undefined {
  if (!Number.isFinite(value)) return undefined
  return parse(String(value))
}

/** A decimal written as JSON writes numbers, with an exponent or without. */
function parse(text: string): Decimal | undefined {
  const match = /^(-?)(\d+)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/.exec(text)
  if (!match) return undefined
  const [, sign, whole, fraction = "", exponent = "0"] = match
  let n = BigInt(whole + fraction)
  let scale = fraction.length - Number(exponent)
  if (scale < 0) {
    n *= 10n ** BigInt(-scale)
    scale = 0
  }
  return { n: sign ? -n : n, scale }
}

/** a's value scaled to `scale` (scale >= a.scale). */
const at = (a: Decimal, scale: number) => a.n * 10n ** BigInt(scale - a.scale)

/**
 * The bounds a value's schema puts on a number it holds, when the walker can
 * hold them all: an integer or number type, at least one bound, and nothing
 * else on the number the walker would have to know (a numeric enum or const
 * is already exact). Undefined otherwise.
 */
export function numberBounds(schema: Record<string, unknown> | null): NumberBounds | undefined {
  if (!schema || "enum" in schema || "const" in schema) return undefined
  const integer = schema.type === "integer"
  if (!integer && schema.type !== "number") return undefined
  const bounds: NumberBounds = { integer, minExclusive: false, maxExclusive: false }
  const number = (key: string) => (typeof schema[key] === "number" ? decimal(schema[key] as number) : undefined)
  const pick = (inclusive: Decimal | undefined, exclusive: Decimal | undefined, lower: boolean) => {
    if (!inclusive) return exclusive ? { value: exclusive, exclusive: true } : undefined
    if (!exclusive) return { value: inclusive, exclusive: false }
    // The tighter one holds.
    const scale = Math.max(inclusive.scale, exclusive.scale)
    const a = at(inclusive, scale), b = at(exclusive, scale)
    return (lower ? b >= a : b <= a) ? { value: exclusive, exclusive: true } : { value: inclusive, exclusive: false }
  }
  // Draft 4 writes exclusiveMinimum and exclusiveMaximum as booleans beside minimum and maximum.
  const lowerExclusive = schema.exclusiveMinimum === true
  const upperExclusive = schema.exclusiveMaximum === true
  const lower = pick(lowerExclusive ? undefined : number("minimum"), lowerExclusive ? number("minimum") : number("exclusiveMinimum"), true)
  const upper = pick(upperExclusive ? undefined : number("maximum"), upperExclusive ? number("maximum") : number("exclusiveMaximum"), false)
  if (lower) {
    bounds.min = lower.value
    bounds.minExclusive = lower.exclusive
  }
  if (upper) {
    bounds.max = upper.value
    bounds.maxExclusive = upper.exclusive
  }
  const step = schema.multipleOf
  if (integer && typeof step === "number" && Number.isSafeInteger(step) && step > 0) bounds.step = BigInt(step)
  return bounds.min || bounds.max || bounds.step ? bounds : undefined
}

/** Whether a schema bounds a number anywhere (see numberBounds). */
export function numberBounded(schema: unknown, depth = 0): boolean {
  if (depth > 64) return false
  if (Array.isArray(schema)) return schema.some((item) => numberBounded(item, depth + 1))
  if (!isRecord(schema)) return false
  if (numberBounds(schema)) return true
  return Object.entries(schema).some(([key, value]) => key !== "enum" && key !== "const" && key !== "default" && key !== "examples" && numberBounded(value, depth + 1))
}

/** The bytes a number is written with, as far as the walker follows it. */
export const numberByte = (code: number) =>
  (code >= 0x30 && code <= 0x39) || code === 0x2d || code === 0x2e || code === 0x2b || code === 0x65 || code === 0x45

/** A plain number's start: an optional minus, then digits (no leading zero), then for a `number` a fraction. */
const PREFIX = { integer: /^-?(?:0|[1-9]\d*)?$/, number: /^-?(?:(?:0|[1-9]\d*)(?:\.\d*)?)?$/ }

/**
 * An interval of values, as decimals at one scale: lo to hi (undefined for
 * no end), each end in it or not.
 */
type Interval = { lo?: bigint; loIn: boolean; hi?: bigint; hiIn: boolean }

/** ceil(a / b) and floor(a / b) for b > 0. */
const ceilDiv = (a: bigint, b: bigint) => (a >= 0n ? (a + b - 1n) / b : -((-a) / b))
const floorDiv = (a: bigint, b: bigint) => (a >= 0n ? a / b : -((-a + b - 1n) / b))

/** Whether an interval (at `scale`) and the bounds share a value: for an integer, a whole one (and a multiple of its step). */
function meets(range: Interval, bounds: NumberBounds, scale: number): boolean {
  let { lo, loIn, hi, hiIn } = range
  if (bounds.min) {
    const min = at(bounds.min, scale)
    if (lo === undefined || min > lo || (min === lo && bounds.minExclusive)) {
      lo = min
      loIn = !bounds.minExclusive
    }
  }
  if (bounds.max) {
    const max = at(bounds.max, scale)
    if (hi === undefined || max < hi || (max === hi && bounds.maxExclusive)) {
      hi = max
      hiIn = !bounds.maxExclusive
    }
  }
  if (!bounds.integer) return lo === undefined || hi === undefined || lo < hi || (lo === hi && loIn && hiIn)
  // Whole numbers k * step, as decimals at `scale`: k * unit.
  const unit = (bounds.step ?? 1n) * 10n ** BigInt(scale)
  const first = lo === undefined ? undefined : loIn ? ceilDiv(lo, unit) : floorDiv(lo, unit) + 1n
  const last = hi === undefined ? undefined : hiIn ? floorDiv(hi, unit) : ceilDiv(hi, unit) - 1n
  return first === undefined || last === undefined || first <= last
}

/**
 * Whether a number begun as `text` can still end inside its bounds, written
 * plainly (see PREFIX). With `ended`, whether `text` as it stands is one.
 */
export function numberFits(text: string, bounds: NumberBounds, ended = false): boolean {
  if (!(bounds.integer ? PREFIX.integer : PREFIX.number).test(text)) return false
  const negative = text.startsWith("-")
  const body = negative ? text.slice(1) : text
  const [whole, fraction] = body.split(".") as [string, string | undefined]
  if (ended) {
    if (whole === "" || fraction === "") return false
    const value = parse(text)!
    const scale = Math.max(value.scale, bounds.min?.scale ?? 0, bounds.max?.scale ?? 0)
    const v = at(value, scale)
    return meets({ lo: v, loIn: true, hi: v, hiIn: true }, bounds, scale)
  }
  const scale = Math.max(fraction?.length ?? 0, bounds.min?.scale ?? 0, bounds.max?.scale ?? 0)
  const one = 10n ** BigInt(scale)
  // The values the rest can make, as magnitudes: lo to hi.
  const ranges: Array<Interval> = []
  if (whole === "") ranges.push({ lo: 0n, loIn: true, hiIn: false })
  else if (fraction !== undefined) {
    // I.F, then more digits: [I.F, I.F + 10^-|F|).
    const value = at(parse(`${whole}.${fraction}`)!, scale)
    ranges.push({ lo: value, loIn: true, hi: value + 10n ** BigInt(scale - fraction.length), hiIn: false })
  } else {
    const digits = BigInt(whole)
    if (digits === 0n) {
      // 0 takes no more digits; a number's fraction makes [0, 1).
      ranges.push(bounds.integer ? { lo: 0n, loIn: true, hi: 0n, hiIn: true } : { lo: 0n, loIn: true, hi: one, hiIn: false })
    } else {
      // k more digits: I * 10^k to (I + 1) * 10^k, the last one in for an integer, out for a number (its fraction).
      // Past enough digits to clear every bound and the step, a longer one adds nothing new.
      const ends = [bounds.min, bounds.max].filter((end): end is Decimal => !!end).map((end) => (end.n < 0n ? -end.n : end.n).toString().length - end.scale)
      const most = Math.max(0, ...ends) + (bounds.step ?? 1n).toString().length + 1
      for (let k = 0; k <= most; k++) {
        const size = 10n ** BigInt(k)
        const lo = digits * size * one
        ranges.push(bounds.integer ? { lo, loIn: true, hi: lo + (size - 1n) * one, hiIn: true } : { lo, loIn: true, hi: lo + size * one, hiIn: false })
      }
    }
  }
  return ranges.some((range) =>
    meets(negative ? { lo: range.hi === undefined ? undefined : -range.hi, loIn: range.hiIn, hi: -range.lo!, hiIn: range.loIn } : range, bounds, scale)
  )
}
