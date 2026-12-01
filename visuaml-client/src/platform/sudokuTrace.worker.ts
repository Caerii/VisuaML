import { loadSudokuBytes, loadSudokuPage, verifySudokuPage, type SudokuPuzzle } from './sudokuWasm';
import type { SudokuInstruction } from './sudokuTraceWasm';
import { prepareSudokuMachine, SudokuNeuralMachine, type SudokuMemoryAccess } from './sudokuNeuralMachine';

export type SudokuTraceRequest =
  | { kind: 'run'; puzzle: SudokuPuzzle; pace: 'follow' | 'full' }
  | { kind: 'pause' }
  | { kind: 'resume' };

export interface SudokuSample {
  visits: number;
  activeMs: number;
  writes: number;
  reversals: number;
  grid: string;
  recent: SudokuInstruction[];
  counts: { opcode: string; visits: number }[];
  locals: number[];
  stack: number[];
  memory?: SudokuMemoryAccess;
  memoryCommits: number;
  move?: { cell: number; digit: number; undo: boolean; at: number };
}

export type SudokuTraceMessage =
  | { kind: 'ready' }
  | { kind: 'paused' }
  | { kind: 'sample'; sample: SudokuSample }
  | { kind: 'done'; sample: SudokuSample; solved: boolean }
  | { kind: 'error'; message: string };

const send = (event: SudokuTraceMessage) => self.postMessage(event);
let paused = false;
let resume: (() => void) | undefined;

async function tracePuzzle(puzzle: SudokuPuzzle, pace: 'follow' | 'full') {
  const program = prepareSudokuMachine(await loadSudokuBytes());
  // This buffer is data only. The solver's opcodes run in SudokuNeuralMachine.
  const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
  const blanks = await loadSudokuPage(memory, puzzle);
  const view = new DataView(memory.buffer);
  const machine = new SudokuNeuralMachine(program, view, blanks);
  const follow = pace === 'follow';
  // The archive controls only the display pace. The runner counts its own steps.
  const batch = follow ? Math.max(128, Math.ceil(puzzle.steps / 68)) : 32768;
  let activeMs = 0;
  let lastSample = performance.now();

  function snapshot(): SudokuSample {
    return {
      visits: machine.visits, activeMs,
      writes: machine.writes, reversals: machine.reversals,
      grid: machine.grid, recent: machine.recent, counts: machine.frequencies,
      locals: machine.locals, stack: machine.workingStack, memory: machine.memoryAccess,
      memoryCommits: machine.memoryCommits, move: machine.move,
    };
  }

  send({ kind: 'ready' });
  while (machine.result === undefined) {
    const remaining = 4_000_000 - machine.visits;
    if (remaining <= 0) throw new Error('The trace exceeded the supported Sudoku workload.');
    const start = performance.now();
    machine.advance(Math.min(batch, remaining));
    activeMs += performance.now() - start;
    if (machine.result !== undefined) break;

    const now = performance.now();
    if (follow || now - lastSample >= 50) {
      send({ kind: 'sample', sample: snapshot() });
      lastSample = now;
    }
    if (follow) {
      await new Promise<void>((resolve) => setTimeout(resolve, 75));
      while (paused) {
        send({ kind: 'paused' });
        await new Promise<void>((resolve) => { resume = resolve; });
      }
    }
  }
  const sample = snapshot();
  machine.copyPageTo(view);
  const { solved } = await verifySudokuPage(memory, machine.result, puzzle);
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
      break;
  }
});
