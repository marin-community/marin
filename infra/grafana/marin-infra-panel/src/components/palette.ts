export const STATUS_COLORS: Record<string, string> = {
  SUCCESS: '#10b981',
  FAILURE: '#f43f5e',
  ERROR: '#e11d48',
  PENDING: '#f59e0b',
  EXPECTED: '#f59e0b',
  NONE: '#475569',
};

export const SERIES_COLORS = ['#f59e0b', '#10b981', '#06b6d4', '#8b5cf6', '#f43f5e'];

// Fleet allocation charts. Bands keep one colour and one stacking order (bottom first) everywhere.
export const BAND_COLORS: Array<[string, string]> = [
  ['production', '#e15759'],
  ['interactive', '#5778a4'],
  ['batch', '#f28e2b'],
  ['scavenger', '#6a9f58'],
  ['system', '#a87c9f'],
  ['unknown', '#b8b0ac'],
];
// One colour per named user; the bridge names up to 19 users, one fewer than there are colours.
export const USER_COLORS = [
  '#4e79a7', '#a0cbe8', '#f28e2b', '#ffbe7d', '#59a14f', '#8cd17d', '#b6992d', '#f1ce63', '#499894', '#86bcb6',
  '#e15759', '#ff9d9a', '#3d6b8f', '#e6a0c4', '#d37295', '#fabfd2', '#b07aa1', '#d4a6c8', '#9d7660', '#d7b5a6',
];
export const OTHER_COLOR = '#b8b0ac';
