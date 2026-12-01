// @vitest-environment node

import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, it } from 'vitest';
import { evidence, loadSudokuPage, verifySudokuPage, type SudokuInstance } from './sudokuWasm';
import { instrumentSudoku } from './sudokuTraceWasm';

it('counts actual solver instructions and board writes without changing archived memory', async () => {
  const bytes = readFileSync(resolve('../benchmarks/results/v58-stateful-scale-7125937/sudoku.wasm'));
  const { bytes: observed, trace } = instrumentSudoku(bytes);
  const module = await WebAssembly.compile(observed);
  const expected: Record<string, number> = { classic: 79433, escargot: 2071368, classic_unsatisfiable: 12754 };

  for (const puzzle of evidence.puzzles) {
    let visits = 0;
    let placed = 0;
    let undone = 0;
    const instance = await WebAssembly.instantiate(module, { trace: { visit(site: number) {
      if (site >= 0) {
        if (!trace[site]) throw new Error('Probe has no instruction.');
        visits++;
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
    const result = await verifySudokuPage(memory, run(blanks), puzzle);
    expect(visits).toBe(expected[puzzle.id]);
    expect(placed - undone).toBe(result.solved ? blanks : 0);
    if (puzzle.id === 'escargot') expect({ placed, undone }).toEqual({ placed: 778, undone: 720 });
  }
});
