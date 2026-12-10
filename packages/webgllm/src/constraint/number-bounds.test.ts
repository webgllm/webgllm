import assert from "node:assert/strict"
import { test } from "node:test"
import { createConstraint, tokenAllowed, validateStructuredValue, type Constraint } from "./index.js"
import { numberBounded, numberBounds, numberFits } from "./number-bounds.js"

const EOS = 256
const encoder = new TextEncoder()
// Every byte as a token, then tokens of several bytes as models have them.
const EXTRA = [" 0", "0,", " \"\",", "62", "-1", "1}", "1.5", "[-", "[1", '": 0', '": 2', "0}"]
const tokenizer = {
  tokens: [...Array.from({ length: 257 }, (_, id) => (id === EOS ? [] : [id])), ...EXTRA.map((text) => [...encoder.encode(text)])],
  eos_token_id: EOS,
  special_token_ids: [EOS]
}
const extra = (text: string) => 257 + EXTRA.indexOf(text)
const byte = (char: string) => char.charCodeAt(0)
const allows = (c: Constraint, token: number) => tokenAllowed(c.computeMask(), token)
function accept(c: Constraint, text: string) {
  for (const token of encoder.encode(text)) {
    assert.ok(allows(c, token), `byte ${JSON.stringify(String.fromCharCode(token))} of ${JSON.stringify(text)} is allowed`)
    c.accept(token)
  }
}
const fits = (schema: Record<string, unknown>, text: string, ended = false) => numberFits(text, numberBounds(schema)!, ended)

test("a number that can still reach its bounds fits; one that can't, or ends outside them, doesn't", () => {
  const atLeastOne = { type: "integer", minimum: 1 }
  assert.equal(fits(atLeastOne, "0"), false, "0 takes no more digits")
  assert.equal(fits(atLeastOne, "-"), false)
  assert.equal(fits(atLeastOne, "1"), true)
  assert.equal(fits(atLeastOne, "1", true), true)
  assert.equal(fits(atLeastOne, "62", true), true)
  assert.equal(fits(atLeastOne, "1.", false), false, "an integer has no fraction")
  assert.equal(fits(atLeastOne, "1e"), false, "a bounded number has no exponent")

  const days = { type: "integer", minimum: 10, maximum: 15 }
  assert.equal(fits(days, "1"), true, "10 to 15 are ahead")
  assert.equal(fits(days, "1", true), false)
  assert.equal(fits(days, "2"), false, "2, 20 and on are all outside")
  assert.equal(fits(days, "15", true), true)
  assert.equal(fits(days, "16"), false)

  const below = { type: "integer", maximum: -3 }
  assert.equal(fits(below, "-"), true)
  assert.equal(fits(below, "-2", true), false)
  assert.equal(fits(below, "-2"), true, "-20 and on")
  assert.equal(fits(below, "0"), false)
  assert.equal(fits(below, "4"), false)

  const exclusive = { type: "integer", exclusiveMinimum: 0, exclusiveMaximum: 3 }
  assert.equal(fits(exclusive, "0"), false)
  assert.equal(fits(exclusive, "2", true), true)
  assert.equal(fits(exclusive, "3"), false)
  // Draft 4: the booleans make minimum and maximum exclusive.
  assert.equal(fits({ type: "integer", minimum: 0, exclusiveMinimum: true }, "0"), false)
  assert.equal(fits({ type: "integer", maximum: 3, exclusiveMaximum: true }, "3"), false)

  const even = { type: "integer", minimum: 1, maximum: 9, multipleOf: 2 }
  assert.equal(fits(even, "3", true), false)
  assert.equal(fits(even, "4", true), true)
  assert.equal(fits(even, "1"), false, "1 and 10 to 19 hold no even number from 1 to 9")
  assert.equal(fits({ type: "integer", multipleOf: 5 }, "1"), true, "10 and 15 are ahead")

  const share = { type: "number", minimum: 0.5, maximum: 1 }
  assert.equal(fits(share, "0"), true, "0.5 is ahead")
  assert.equal(fits(share, "0.4"), false)
  assert.equal(fits(share, "0.4", true), false)
  assert.equal(fits(share, "0.5", true), true)
  assert.equal(fits(share, "1.0", true), true)
  assert.equal(fits(share, "1.01"), false)
  assert.equal(fits(share, "1."), true, "1.0 is ahead")
  assert.equal(fits(share, "1.", true), false, "a fraction needs a digit")
  assert.equal(fits(share, "2"), false)
  assert.equal(fits({ type: "number", exclusiveMinimum: 0.1 }, "0.1", true), false)
  assert.equal(fits({ type: "number", exclusiveMinimum: 0.1 }, "0.1"), true, "0.11 is ahead")
  assert.equal(fits({ type: "number", minimum: 1e-7 }, "0.0000001", true), true)
})

test("only numbers the walker can hold have bounds: one integer or number type (null beside it too), or numeric values", () => {
  assert.equal(numberBounds({ type: "integer" }), undefined)
  assert.equal(numberBounds({ type: "string", minimum: 1 }), undefined)
  assert.equal(numberBounds({ type: ["integer", "string"], minimum: 1 }), undefined)
  assert.ok(numberBounds({ type: ["integer", "null"], minimum: 1 }))
  assert.deepEqual(numberBounds({ type: "integer", minimum: 2, enum: [1, 2, 2.5, "3"] })?.values, ["2"])
  assert.deepEqual(numberBounds({ enum: ["a", 0.5] })?.values, ["0.5"])
  assert.equal(numberBounds({ enum: ["a", "b"] }), undefined)
  assert.equal(numberBounds({ type: "number", multipleOf: 0.5 }), undefined, "a number's multipleOf stays with the full schema")
  assert.ok(numberBounds({ type: "integer", multipleOf: 3 }))
})

const board = { type: "string", enum: ["deck", "mainboard", "sideboard", "maybeboard", "commandzone"] }
const cards = {
  type: "array",
  items: {
    type: "object",
    properties: { cardName: { type: "string" }, quantity: { type: "integer", minimum: 1 }, board },
    required: ["cardName", "quantity", "board"],
    additionalProperties: false
  }
}

test("removeCardsByName's quantity: 0 is refused where LFM3 wrote it, so the call can't fail at its comma", async () => {
  // LFM3 1.7B, "remove all the cards from my deck": [{"cardName": "", "quantity": 0, then "schema-mismatch".
  const c = await createConstraint({ schema: cards, tokenizer })
  accept(c, '[{"cardName": "", "quantity":')
  assert.equal(allows(c, extra(" 0")), false)
  assert.equal(allows(c, extra("-1")), false)
  assert.equal(allows(c, byte(" ")), true)
  accept(c, " ")
  assert.equal(allows(c, byte("0")), false)
  assert.equal(allows(c, extra("0,")), false)
  assert.equal(allows(c, byte("-")), false)
  assert.equal(allows(c, extra("62")), true)
  assert.equal(allows(c, extra("1.5")), false)
  accept(c, "62")
  assert.equal(allows(c, byte(",")), true)
  accept(c, ', "board": "deck"}, {"cardName": "x", "quantity": ')
  assert.equal(allows(c, byte("0")), false, "every item's quantity")
  assert.equal(allows(c, extra("1}")), false, "a required board is still to come")
  accept(c, '1, "board": "sideboard"}]')
  assert.equal(c.complete, true)
  c.dispose()
})

test("a bounded root number: held from its first digit, ending where the full schema takes it", async () => {
  const c = await createConstraint({ schema: { type: "integer", minimum: 10, maximum: 15 }, tokenizer })
  assert.equal(allows(c, byte("2")), false)
  assert.equal(allows(c, byte("0")), false)
  accept(c, "1")
  assert.equal(allows(c, EOS), false)
  assert.equal(allows(c, byte("6")), false)
  accept(c, "5")
  assert.equal(allows(c, EOS), true)
  assert.equal(allows(c, byte("0")), false)
  c.dispose()
})

test("a number's bounds in a nullable choice and through a $ref are held too", async () => {
  const schema = {
    type: "object",
    properties: { a: { anyOf: [{ type: "number", minimum: 0.5 }, { type: "null" }] }, b: { $ref: "#/$defs/count" } },
    required: ["a", "b"],
    additionalProperties: false,
    $defs: { count: { type: "integer", maximum: 3 } }
  }
  const c = await createConstraint({ schema, tokenizer })
  accept(c, '{"a": 0.')
  assert.equal(allows(c, byte("4")), false)
  accept(c, '5, "b": ')
  assert.equal(allows(c, byte("4")), false)
  accept(c, "3}")
  assert.equal(c.complete, true)
  c.dispose()
})

test("a token that starts a bounded number partway through its bytes is held too", async () => {
  // LFM3's token 43140 is `[-`: taken first in an array of positive integers, it left no way to go on.
  const c = await createConstraint({ schema: { type: "array", items: { type: "integer", minimum: 1 } }, tokenizer })
  assert.equal(allows(c, extra("[-")), false)
  assert.equal(allows(c, extra("[1")), true)
  c.dispose()
  const key = await createConstraint({ schema: { type: "object", properties: { quantity: { type: "integer", minimum: 1 } }, required: ["quantity"], additionalProperties: false }, tokenizer })
  accept(key, '{"quantity')
  assert.equal(allows(key, extra('": 0')), false, "the key's closing quote, then the number")
  assert.equal(allows(key, extra('": 2')), true)
  key.dispose()
})

test("a nullable integer, and a numeric enum or const, are held as well", async () => {
  const nullable = await createConstraint({ schema: { type: "object", properties: { n: { type: ["integer", "null"], minimum: 1 } }, required: ["n"], additionalProperties: false }, tokenizer })
  accept(nullable, '{"n": ')
  assert.equal(allows(nullable, byte("0")), false)
  assert.equal(allows(nullable, byte("n")), true, "null stays")
  accept(nullable, "2}")
  assert.equal(nullable.complete, true)
  nullable.dispose()

  const listed = await createConstraint({ schema: { type: "object", properties: { n: { type: "integer", minimum: 2, enum: [1, 2, 3, 30] } }, required: ["n"], additionalProperties: false }, tokenizer })
  accept(listed, '{"n": ')
  assert.equal(allows(listed, byte("0")), false)
  assert.equal(allows(listed, byte("1")), false, "1 is below the minimum")
  assert.equal(allows(listed, byte("4")), false)
  accept(listed, "3")
  assert.equal(allows(listed, byte("}")), true)
  assert.equal(allows(listed, extra("0}")), true, "30")
  assert.equal(allows(listed, byte("1")), false)
  listed.dispose()

  const constant = await createConstraint({ schema: { type: "array", items: { const: 7 } }, tokenizer })
  accept(constant, "[")
  assert.equal(allows(constant, byte("8")), false)
  accept(constant, "7]")
  assert.equal(constant.complete, true)
  constant.dispose()
})

test("checking a parsed value takes any spelling of a number the schema allows", async () => {
  // JSON.stringify(0.0000001) is 1e-7: valid, though a bounded number is generated without an exponent.
  assert.equal(await validateStructuredValue({ type: "number", minimum: 0 }, 0.0000001), true)
  assert.equal(await validateStructuredValue({ type: "object", properties: { x: { type: "number", maximum: 1 } } }, { x: 1e-7 }), true)
  assert.equal(await validateStructuredValue({ type: "number", minimum: 0 }, -1e-7), false)
})

test("a large bound is quick: intervals are tested as they come", () => {
  const huge = numberBounds({ type: "number", minimum: 0, maximum: 1e308 })!
  const started = performance.now()
  for (let i = 0; i < 2000; i++) assert.equal(numberFits("12345", huge), true)
  // Against hundreds of BigInt intervals a check before (250 ms for one mask of LFM3's).
  assert.ok(performance.now() - started < 500, `${(performance.now() - started).toFixed(0)} ms for 2000 checks`)
  assert.equal(numberFits("-1", huge), false)
  assert.equal(numberFits("1".repeat(310), huge), false)
})

test("a property named default, enum, const or examples is a schema like any other: its bounds are held", async () => {
  for (const name of ["default", "enum", "const", "examples"]) {
    const c = await createConstraint({ schema: { type: "object", properties: { [name]: { type: "integer", minimum: 1 } }, required: [name], additionalProperties: false }, tokenizer })
    accept(c, `{"${name}": `)
    assert.equal(allows(c, byte("0")), false, name)
    accept(c, "1}")
    assert.equal(c.complete, true)
    c.dispose()
  }
  // A literal that looks like a schema is never read as one.
  assert.equal(numberBounded({ type: "object", default: { type: "integer", minimum: 1 }, examples: [{ type: "integer", minimum: 1 }] }), false)
  assert.equal(numberBounded({ $defs: { default: { type: "integer", minimum: 1 } } }), true)
})
