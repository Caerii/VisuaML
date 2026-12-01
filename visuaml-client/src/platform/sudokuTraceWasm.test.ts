// @vitest-environment node

import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, it } from 'vitest';
import { evidence, loadSudokuPage, verifySudokuPage, type SudokuInstance } from './sudokuWasm';
import { instrumentSudoku } from './sudokuTraceWasm';
import { prepareSudokuMachine, SudokuNeuralMachine } from './sudokuNeuralMachine';

it('matches native WASM instructions, board writes, result, and all guest memory on the fixed-gate machine', async () => {
  const bytes = readFileSync(resolve('../benchmarks/results/v58-stateful-scale-7125937/sudoku.wasm'));
  const { bytes: observed, trace } = instrumentSudoku(bytes);
  const module = await WebAssembly.compile(observed);
  const program = prepareSudokuMachine(Uint8Array.from(bytes));
  const siteNumbers = new Map(program.routes.filter(({ opcode }) => opcode !== 'else' && opcode !== 'end')
    .map((route, index) => [route, index]));
  const batch = 257;
  const expected: Record<string, number> = { classic: 79433, escargot: 2071368, classic_unsatisfiable: 12754 };

  for (const puzzle of evidence.puzzles) {
    let visits = 0;
    let placed = 0;
    let undone = 0;
    const history: number[] = [];
    const checkpoints: number[][] = [];
    const nativeCounts = new Map<string, number>();
    const instance = await WebAssembly.instantiate(module, { trace: { visit(site: number) {
      if (site >= 0) {
        if (!trace[site]) throw new Error('Probe has no instruction.');
        const opcode = trace[site].opcode;
        nativeCounts.set(opcode, (nativeCounts.get(opcode) ?? 0) + 1);
        history[visits % 8] = site;
        visits++;
        if (visits % batch === 0) checkpoints.push(Array.from({ length: 8 }, (_, i) => history[(visits + i) % 8]));
        return;
      }
      const undo = site > -325;
      const address = -site - (undo ? 1 : 325);
      if (address < 0 || address > 320 || address % 4) throw new Error('Probe has no board cell.');
      if (undo) undone++;
      else placed++;
    } } });
    const { run, memory } = instance.exports as unknown as SudokuInstance;
    const blanks = await loadSudokuPage(memory, puzzle);
    const returned = run(blanks);
    const result = await verifySudokuPage(memory, returned, puzzle);
    expect(visits).toBe(expected[puzzle.id]);
    expect(placed - undone).toBe(result.solved ? blanks : 0);
    if (puzzle.id === 'escargot') expect({ placed, undone }).toEqual({ placed: 778, undone: 720 });

    const fixedMemory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
    const fixed = new SudokuNeuralMachine(program, new DataView(fixedMemory.buffer), await loadSudokuPage(fixedMemory, puzzle));
    for (const checkpoint of checkpoints) {
      fixed.advance(batch);
      expect(fixed.recent.map((route) => siteNumbers.get(route))).toEqual(checkpoint);
    }
    fixed.advance(batch);
    expect(fixed.result).toBe(returned);
    expect(fixed.visits).toBe(visits);
    expect(fixed.writes).toBe(placed);
    expect(fixed.reversals).toBe(undone);
    expect(new Map(fixed.frequencies.map(({ opcode, visits }) => [opcode, visits]))).toEqual(nativeCounts);
    expect(Buffer.from(fixedMemory.buffer).equals(Buffer.from(memory.buffer))).toBe(true);
  }
}, 20_000);
