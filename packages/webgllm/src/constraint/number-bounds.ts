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
 * multipleOf too; a `number`'s multipleOf is left to the full schema. A
 * numeric enum or const (which prunableSchema takes out of the masks too)
 * is held to its values' spellings, those inside the bounds.
 *
 * Only when generating: checking a parsed value (validateStructuredValue)
 * takes any spelling, `1e-7` too, and leaves the bounds to the full schema.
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
  /** A numeric enum's or const's values inside the bounds, as JSON writes them: the number is one of them. */
  values?: Array<string>
  /** Past this many more digits a whole part clears every bound and the step (see numberFits); set with the bounds. */
  digits?: number
  /** The bounds at each scale they were tested at (see scaled). */
  scales?: Map<number, Scaled>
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
 * hold them: an integer or number type (alone, or beside null), or a numeric
 * enum or const, with at least one bound or value to hold. Undefined
 * otherwise.
 */
export function numberBounds(schema: Record<string, unknown> | null): NumberBounds | undefined {
  if (!schema) return undefined
  // Read once a schema: every token a mask tries at a number reads it again.
  if (known.has(schema)) return known.get(schema)
  const bounds = readBounds(schema)
  known.set(schema, bounds)
  return bounds
}
const known = new WeakMap<object, NumberBounds | undefined>()

function readBounds(schema: Record<string, unknown>): NumberBounds | undefined {
  const types = typeof schema.type === "string" ? [schema.type] : Array.isArray(schema.type) ? schema.type.filter((type) => type !== "null") : undefined
  const literals = "const" in schema ? [schema.const] : Array.isArray(schema.enum) ? schema.enum : undefined
  const numbers = literals?.filter((value): value is number => typeof value === "number" && Number.isFinite(value))
  // A number there: one type, integer or number, or numbers among the enum's values.
  if (types && !(types.length === 1 && (types[0] === "integer" || types[0] === "number"))) return undefined
  if (!types && !numbers?.length) return undefined
  const integer = types?.[0] === "integer"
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
  if (literals) {
    // Exactly the values (those of the type, inside the bounds), as JSON writes them; none leaves no number to write.
    bounds.values = (numbers ?? [])
      .filter((value) => (!integer || Number.isInteger(value)) && valueFits(decimal(value)!, bounds))
      .map((value) => JSON.stringify(value))
    return bounds
  }
  if (!bounds.min && !bounds.max && !bounds.step) return undefined
  const ends = [bounds.min, bounds.max].filter((end): end is Decimal => !!end).map((end) => (end.n < 0n ? -end.n : end.n).toString().length - end.scale)
  bounds.digits = Math.max(0, ...ends) + (bounds.step ?? 1n).toString().length + 1
  return bounds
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

/** ceil(a / b) and floor(a / b) for b > 0. */
const ceilDiv = (a: bigint, b: bigint) => (a >= 0n ? (a + b - 1n) / b : -((-a) / b))
const floorDiv = (a: bigint, b: bigint) => (a >= 0n ? a / b : -((-a + b - 1n) / b))

/** The bounds as decimals at one scale, to test intervals against. */
type Scaled = { min?: bigint; minIn: boolean; max?: bigint; maxIn: boolean; unit?: bigint }
function scaled(bounds: NumberBounds, scale: number): Scaled {
  const known = bounds.scales?.get(scale)
  if (known) return known
  const out: Scaled = {
    min: bounds.min && at(bounds.min, scale),
    minIn: !bounds.minExclusive,
    max: bounds.max && at(bounds.max, scale),
    maxIn: !bounds.maxExclusive,
    // An integer's values k * step, as decimals at `scale`: k * unit.
    unit: bounds.integer ? (bounds.step ?? 1n) * 10n ** BigInt(scale) : undefined
  }
  ;(bounds.scales ??= new Map()).set(scale, out)
  return out
}

/** Whether lo to hi (undefined for no end; each end in or not) shares a value with the bounds: for an integer, a whole one (a multiple of its step). */
function meets(b: Scaled, lo: bigint | undefined, loIn: boolean, hi: bigint | undefined, hiIn: boolean): boolean {
  if (b.min !== undefined && (lo === undefined || b.min > lo || (b.min === lo && !b.minIn))) {
    lo = b.min
    loIn = b.minIn
  }
  if (b.max !== undefined && (hi === undefined || b.max < hi || (b.max === hi && !b.maxIn))) {
    hi = b.max
    hiIn = b.maxIn
  }
  if (b.unit === undefined) return lo === undefined || hi === undefined || lo < hi || (lo === hi && loIn && hiIn)
  const first = lo === undefined ? undefined : loIn ? ceilDiv(lo, b.unit) : floorDiv(lo, b.unit) + 1n
  const last = hi === undefined ? undefined : hiIn ? floorDiv(hi, b.unit) : ceilDiv(hi, b.unit) - 1n
  return first === undefined || last === undefined || first <= last
}

/** Whether a value is inside the bounds. */
function valueFits(value: Decimal, bounds: NumberBounds): boolean {
  const scale = Math.max(value.scale, bounds.min?.scale ?? 0, bounds.max?.scale ?? 0)
  const v = at(value, scale)
  return meets(scaled(bounds, scale), v, true, v, true)
}

/**
 * Whether a number begun as `text` can still end inside its bounds, written
 * plainly (see PREFIX), or as one of its values. With `ended`, whether `text`
 * as it stands is one.
 */
export function numberFits(text: string, bounds: NumberBounds, ended = false): boolean {
  if (bounds.values) return ended ? bounds.values.includes(text) : bounds.values.some((value) => value.startsWith(text))
  if (!(bounds.integer ? PREFIX.integer : PREFIX.number).test(text)) return false
  const negative = text.startsWith("-")
  const body = negative ? text.slice(1) : text
  const [whole, fraction] = body.split(".") as [string, string | undefined]
  if (ended) return whole !== "" && fraction !== "" && valueFits(parse(text)!, bounds)
  const scale = Math.max(fraction?.length ?? 0, bounds.min?.scale ?? 0, bounds.max?.scale ?? 0)
  const b = scaled(bounds, scale)
  const one = 10n ** BigInt(scale)
  // The values the rest can make, as magnitudes lo to hi, signed.
  const fits = (lo: bigint, loIn: boolean, hi: bigint | undefined, hiIn: boolean) =>
    negative ? meets(b, hi === undefined ? undefined : -hi, hiIn, -lo, loIn) : meets(b, lo, loIn, hi, hiIn)
  if (whole === "") return fits(0n, true, undefined, false)
  if (fraction !== undefined) {
    // I.F, then more digits: [I.F, I.F + 10^-|F|).
    const value = at(parse(`${whole}.${fraction}`)!, scale)
    return fits(value, true, value + 10n ** BigInt(scale - fraction.length), false)
  }
  const digits = BigInt(whole)
  // 0 takes no more digits; a number's fraction makes [0, 1).
  if (digits === 0n) return bounds.integer ? fits(0n, true, 0n, true) : fits(0n, true, one, false)
  // k more digits: I * 10^k to (I + 1) * 10^k, the last one in for an integer, out for a number (its fraction).
  // Each k's interval lies past the last one's: tested as they come, the first that fits ends it, and
  // once one starts past the bound on that side, none after can fit. Past enough digits to clear every
  // bound and the step, a longer one adds nothing new.
  const most = bounds.digits ?? 0
  const past = negative ? (b.min === undefined ? undefined : -b.min) : b.max
  let size = 1n
  for (let k = 0; k <= most; k++, size *= 10n) {
    const lo = digits * size * one
    if (past !== undefined && lo > past) return false
    if (bounds.integer ? fits(lo, true, lo + (size - 1n) * one, true) : fits(lo, true, lo + size * one, false)) return true
  }
  return false
}
