/**
 * Whether `test` holds for a schema or any schema inside it, reached by its
 * keywords: maps of schemas (properties, $defs, …), single schemas (items,
 * not, …) and lists of them (anyOf, prefixItems, …). Names in a map are a
 * property's or definition's own (a property named `default` or `enum` is a
 * schema like any other), and values that aren't schemas (enum, const,
 * default, examples) are never read as ones.
 */
export function someSchema(schema: unknown, test: (node: Record<string, unknown>) => boolean, depth = 0): boolean {
  if (depth > 64 || !isRecord(schema)) return false
  if (test(schema)) return true
  for (const [key, value] of Object.entries(schema)) {
    if (MAPS.has(key)) {
      if (isRecord(value) && Object.values(value).some((item) => someSchema(item, test, depth + 1))) return true
    } else if (SINGLE.has(key)) {
      // `items` may be a list of schemas (draft 2019 and earlier).
      if (Array.isArray(value) ? value.some((item) => someSchema(item, test, depth + 1)) : someSchema(value, test, depth + 1)) return true
    } else if (LISTS.has(key)) {
      if (Array.isArray(value) && value.some((item) => someSchema(item, test, depth + 1))) return true
    }
  }
  return false
}

const MAPS = new Set(["properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"])
const SINGLE = new Set(["items", "additionalItems", "additionalProperties", "contains", "propertyNames", "unevaluatedItems", "unevaluatedProperties", "not", "if", "then", "else"])
const LISTS = new Set(["prefixItems", "anyOf", "oneOf", "allOf"])

const isRecord = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === "object" && !Array.isArray(value)
