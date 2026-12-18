export const MIN_BAR_WIDTH = 8;

export function barCountForWidth(panelWidth) {
  // Reserve chart gutters and enough space for a shortened final bin.
  return Math.max(1, Math.min(80, Math.floor((panelWidth - 100) / (3 * MIN_BAR_WIDTH))));
}

export function barBounds(center, width, left, right) {
  const size = Math.min(right - left, Math.max(MIN_BAR_WIDTH, width));
  const start = Math.max(left, Math.min(center - size / 2, right - size));
  return [start, start + size];
}

export function groupSmallSegments(items, width, minPixels = MIN_BAR_WIDTH, remainderPixels = minPixels) {
  const total = items.reduce((sum, item) => sum + item.count, 0);
  const minimum = total * minPixels / Math.max(width, minPixels);
  const remainderMinimum = total * remainderPixels / Math.max(width, remainderPixels);
  const large = [], small = [];
  for (const item of items) {
    if (item.count > 0) (item.count >= minimum ? large : small).push(item);
  }
  let remainder = small.reduce((sum, item) => sum + item.count, 0);
  if (remainder > 0 && remainder < remainderMinimum && large.length) {
    const smallest = large.reduce((best, item, index) => item.count < large[best].count ? index : best, 0);
    const [item] = large.splice(smallest, 1);
    small.push(item);
    remainder += item.count;
  }
  return [...large.map((item) => ({ items: [item], count: item.count })),
    ...(small.length ? [{ items: small, count: remainder }] : [])]
    .sort((a, b) => items.findIndex((item) => a.items.includes(item)) - items.findIndex((item) => b.items.includes(item)));
}
