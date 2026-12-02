/** Display rules for JSON shown as a tree of collapsible groups. */

const EXPANDED_GROUP_CHARS = 600

/** Whether a nested object or array is small enough to show expanded; larger ones start collapsed. */
export function startsExpanded(value: object): boolean {
  return JSON.stringify(value).length <= EXPANDED_GROUP_CHARS
}
