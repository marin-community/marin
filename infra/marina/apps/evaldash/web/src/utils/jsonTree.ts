/** Display rules for JSON shown as a tree of collapsible groups. */

const EXPANDED_GROUP_ENTRIES = 20

/**
 * Whether a nested object or array starts expanded: one with few entries does. Its long strings
 * are previewed and its own groups decide for themselves, so only its entry count adds rows.
 */
export function startsExpanded(value: object): boolean {
  return Object.keys(value).length <= EXPANDED_GROUP_ENTRIES
}
