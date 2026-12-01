import {
  loadSudokuBytes, loadSudokuPage, readSudokuGrid, verifySudokuPage,
  type SudokuInstance, type SudokuPuzzle,
} from './sudokuWasm';
import { instrumentSudoku, type SudokuInstruction } from './sudokuTraceWasm';

export type SudokuTraceRequest =
  | { kind: 'run'; puzzle: SudokuPuzzle; pace: 'follow' | 'full' }
  | { kind: 'pause' }
  | { kind: 'resume' };

export interface SudokuSample {
  visits: number;
  writes: number;
  reversals: number;
  grid: string;
  recent: SudokuInstruction[];
  counts: { opcode: string; visits: number }[];
  move?: { cell: number; digit: number; undo: boolean };
}

export type SudokuTraceMessage =
  | { kind: 'ready'; paced: boolean }
  | { kind: 'paused' }
  | { kind: 'sample'; sample: SudokuSample }
  | { kind: 'done'; sample: SudokuSample; solved: boolean }
  | { kind: 'error'; message: string };

const engine = WebAssembly as typeof WebAssembly & {
  Suspending?: new (call: (instruction: number) => void | Promise<void>) => WebAssembly.ImportValue;
  promising?: (fn: SudokuInstance['run']) => (blanks: number) => Promise<number>;
};

const send = (event: SudokuTraceMessage) => self.postMessage(event);
let paused = false;
let resume: (() => void) | undefined;

async function waitBetweenBatches() {
  await new Promise<void>((resolve) => setTimeout(resolve, 75));
  while (paused) {
    send({ kind: 'paused' });
    await new Promise<void>((resolve) => { resume = resolve; });
  }
}

async function tracePuzzle(puzzle: SudokuPuzzle, pace: 'follow' | 'full') {
  const { bytes, trace } = instrumentSudoku(await loadSudokuBytes());
  const perSite = new Uint32Array(trace.length);
  const history = new Uint16Array(8);
  // The archived scope determines a sampling cadence only. Every displayed
  // count comes from the probes in this execution.
  const batch = Math.max(128, Math.ceil(puzzle.steps / 68));
  const paced = pace === 'follow' && Boolean(engine.Suspending && engine.promising);
  let visits = 0;
  let writes = 0;
  let reversals = 0;
  let nextSample = batch;
  let lastMove: SudokuSample['move'];
  const boardDigits = Uint8Array.from(puzzle.givens, Number);

  function snapshot(): SudokuSample {
    const recent = Array.from({ length: Math.min(visits, history.length) },
      (_, i) => trace[history[(Math.max(0, visits - history.length) + i) % history.length]]);
    const grouped = new Map<string, number>();
    perSite.forEach((count, i) => {
      if (count) grouped.set(trace[i].opcode, (grouped.get(trace[i].opcode) ?? 0) + count);
    });
    const counts = Array.from(grouped, ([opcode, visits]) => ({ opcode, visits }))
      .sort((a, b) => b.visits - a.visits);
    return { visits, writes, reversals, recent, counts, grid: readSudokuGrid(view), move: lastMove };
  }

  function visit(site: number) {
    if (site < 0) {
      const undo = site > -325;
      const address = -site - (undo ? 1 : 325);
      const cell = address / 4;
      if (!Number.isInteger(cell) || cell < 0 || cell >= boardDigits.length) throw new Error('Sudoku board address is outside its ABI.');
      const digit = undo ? boardDigits[cell] : view.getInt32(address, true);
      boardDigits[cell] = undo ? 0 : digit;
      if (undo) reversals++;
      else writes++;
      lastMove = { cell, digit, undo };
      return;
    }
    if (visits >= 4_000_000) throw new Error('The trace exceeded the supported Sudoku workload.');
    let checkpoint: Promise<void> | undefined;
    if (visits === nextSample) {
      // The currently selected opcode has not started yet.
      send({ kind: 'sample', sample: snapshot() });
      nextSample += batch;
      if (paced) checkpoint = waitBetweenBatches();
    }
    perSite[site]++;
    history[visits % history.length] = site;
    visits++;
    return checkpoint;
  }

  const observer = paced ? new engine.Suspending!(visit) : visit;
  const { instance } = await WebAssembly.instantiate(bytes, { trace: { visit: observer } });
  const { run, memory } = instance.exports as unknown as SudokuInstance;
  const blanks = await loadSudokuPage(memory, puzzle);
  const view = new DataView(memory.buffer);
  send({ kind: 'ready', paced });
  const result = paced ? await engine.promising!(run)(blanks) : run(blanks);
  const sample = snapshot();
  const { solved } = await verifySudokuPage(memory, result, puzzle);
  send({ kind: 'done', sample, solved });
}

self.addEventListener('message', ({ data }: MessageEvent<SudokuTraceRequest>) => {
  switch (data.kind) {
    case 'pause':
      paused = true;
      break;
    case 'resume':
      paused = false;
      resume?.();
      resume = undefined;
      break;
    case 'run':
      void tracePuzzle(data.puzzle, data.pace).catch((error: unknown) => {
        send({ kind: 'error', message: error instanceof Error ? error.message : 'The live trace could not run.' });
      });
  }
});
