export const relu = (value: number) => Math.max(0, value);
export const positive = (value: number) => relu(value) - relu(value - 1);

// On integer input this gate is exactly 0 or 1.
export const nonzero = (value: number) => positive(value) + positive(-value);
