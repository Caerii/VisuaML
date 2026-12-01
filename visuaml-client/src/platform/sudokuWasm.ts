import evidence from './sudokuEvidence.json';

const wasmUrl = new URL('../../../benchmarks/results/v58-stateful-scale-7125937/sudoku.wasm', import.meta.url).href;
export { evidence };
export type SudokuPuzzle = typeof evidence.puzzles[number];

function unit(index: number) {
  const row = Math.floor(index / 9);
  const column = index % 9;
  return [row, column, Math.floor(row / 3) * 3 + Math.floor(column / 3)];
}

function initialPage(givens: string) {
  const board = [...givens].map(Number);
  const page = new Uint8Array(65536).fill(0xa5);
  const view = new DataView(page.buffer);
  const write = (offset: number, value: number) => view.setInt32(offset, value, true);
  const blanks: { cell: number; distinct: number }[] = [];
  const units = board.map((_, index) => unit(index));
  board.forEach((value, cell) => {
    write(cell * 4, value);
    // Offsets are fixed by the archived v58 WASM ABI.
    const neighbors = board.map((_, index) => index).filter((other) => other !== cell &&
      units[cell].some((part, index) => part === units[other][index]));
    const counts = Array<number>(10).fill(0);
    neighbors.forEach((other, index) => {
      write(512 + cell * 80 + index * 4, other * 4);
      if (board[other]) counts[board[other]]++;
    });
    counts.forEach((count, digit) => write(8192 + cell * 40 + digit * 4, count));
    write(12000 + cell * 8, -1);
    write(12004 + cell * 8, 0);
    if (!value) blanks.push({ cell, distinct: counts.filter(Boolean).length });
  });
  blanks.sort((a, b) => b.distinct - a.distinct || a.cell - b.cell);
  blanks.forEach(({ cell }, index) => write(7168 + index * 4, cell * 4));
  return { page, count: blanks.length };
}

async function sha256(bytes: Uint8Array<ArrayBuffer>) {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

let loaded: Promise<WebAssembly.Module> | undefined;
export async function loadSudokuBytes() {
  const response = await fetch(wasmUrl);
  if (!response.ok) throw new Error('The original Sudoku program could not be loaded.');
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (await sha256(bytes) !== evidence.programSha256) throw new Error('The downloaded program differs from the archived WASM.');
  return bytes;
}

export interface SudokuInstance {
  run: (blanks: number) => number;
  memory: WebAssembly.Memory;
}

export async function loadSudokuPage(memory: WebAssembly.Memory, puzzle: SudokuPuzzle) {
  const { page, count } = initialPage(puzzle.givens);
  if (await sha256(page) !== puzzle.inputSha256) throw new Error('The input memory does not match the saved run.');
  new Uint8Array(memory.buffer).set(page);
  return count;
}

export function readSudokuGrid(view: DataView<ArrayBuffer>) {
  return Array.from({ length: 81 }, (_, index) => view.getInt32(index * 4, true)).join('');
}

export async function verifySudokuPage(memory: WebAssembly.Memory, result: number, puzzle: SudokuPuzzle) {
  const grid = readSudokuGrid(new DataView(memory.buffer));
  const matches = result === puzzle.result && grid === puzzle.grid &&
    await sha256(new Uint8Array(memory.buffer)) === puzzle.outputSha256;
  if (!matches) throw new Error('The live run differs from the archived result or memory.');
  return { grid, solved: result === 1 };
}

export async function solveSudoku(puzzle: SudokuPuzzle) {
  loaded ??= loadSudokuBytes().then((bytes) => WebAssembly.compile(bytes))
    .catch((error: unknown) => { loaded = undefined; throw error; });
  const instance = await WebAssembly.instantiate(await loaded);
  const { run, memory } = instance.exports as unknown as SudokuInstance;
  return verifySudokuPage(memory, run(await loadSudokuPage(memory, puzzle)), puzzle);
}
