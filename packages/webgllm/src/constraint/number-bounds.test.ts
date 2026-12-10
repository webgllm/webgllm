import assert from "node:assert/strict"
import { test } from "node:test"
import { createConstraint, tokenAllowed, type Constraint } from "./index.js"
import { numberBounds, numberFits } from "./number-bounds.js"

const EOS = 256
const encoder = new TextEncoder()
// Every byte as a token, then tokens of several bytes as models have them.
const EXTRA = [" 0", "0,", " \"\",", "62", "-1", "1}", "1.5"]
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

test("only numbers the walker can hold have bounds: an integer or number type, no enum or const", () => {
  assert.equal(numberBounds({ type: "integer" }), undefined)
  assert.equal(numberBounds({ type: "string", minimum: 1 }), undefined)
  assert.equal(numberBounds({ type: "integer", minimum: 1, enum: [1, 2] }), undefined)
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
