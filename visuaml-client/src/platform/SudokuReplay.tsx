import { useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { evidence, solveSudoku, type SudokuPuzzle } from './sudokuWasm';

function SudokuBoard({ grid, givens, title }: { grid: string; givens: string; title: string }) {
  return <section aria-label={title}>
    <h3>{title}</h3>
    <div className="rn-sudoku-board" role="table" aria-label={title}>
      {Array.from({ length: 9 }, (_, row) => <div role="row" className="rn-sudoku-row" key={row}>
        {Array.from({ length: 9 }, (_, column) => {
          const index = row * 9 + column;
          const value = grid[index];
          return <span role="cell" key={column} data-filled={givens[index] === '0' && value !== '0'}
            aria-label={`Row ${row + 1}, column ${column + 1}: ${value === '0' ? 'empty' : value}`}>
            {value === '0' ? '' : value}
          </span>;
        })}
      </div>)}
    </div>
  </section>;
}

export function SudokuReplay({ story = false }: { story?: boolean }) {
  const [puzzle, setPuzzle] = useState(evidence.puzzles[0]);
  const [output, setOutput] = useState<Awaited<ReturnType<typeof solveSudoku>>>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const reduced = useReducedMotion();

  async function run(selected: SudokuPuzzle) {
    setBusy(true);
    setError('');
    try { setOutput(await solveSudoku(selected)); }
    catch (error) { setError(error instanceof Error ? error.message : 'The puzzle could not run.'); }
    finally { setBusy(false); }
  }

  return <>
    {!story && <header className="rn-lesson-intro">
      <h2>Can the same machine solve a harder puzzle?</h2>
      <p>Run the original Sudoku program, then swap in AI Escargot or a puzzle whose clues are consistent but have no solution. The program stays the same. Only the board changes.</p>
    </header>}
    <div className="rn-tools rn-demo-controls">
      <label>Puzzle <select aria-label="Puzzle" value={puzzle.id} disabled={busy} onChange={(event) => {
        const selected = evidence.puzzles.find((item) => item.id === event.target.value);
        if (!selected) return;
        setPuzzle(selected);
        setOutput(undefined);
        if (output) void run(selected);
      }}>
        {evidence.puzzles.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
      <button className="rn-primary" type="button" disabled={busy} onClick={() => void run(puzzle)}>{busy ? 'Checking…' : 'Run original WASM'}</button>
    </div>
    <div className="rn-sudoku-pair">
      <SudokuBoard grid={puzzle.givens} givens={puzzle.givens} title="Starting clues" />
      {output && <motion.div initial={reduced ? false : { opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: reduced ? 0 : .2 }}>
        <SudokuBoard grid={output.grid} givens={puzzle.givens} title={output.solved ? 'Solved board' : 'Board after the search'} />
      </motion.div>}
    </div>
    {error && <p role="alert">{error}</p>}
    {output && <div className="rn-explain" role="status">
      <p>{output.solved ? 'Solved. Blue digits were filled by the program.' : 'No solution. The program restored the starting clues.'} The browser’s result and all 64 KiB of memory match the saved run.</p>
      <p>The recorded VisuaML executor took <strong>{puzzle.steps.toLocaleString()} instruction steps</strong> on this board. Switch puzzles to see how much more search the same program needs.</p>
    </div>}
    <details className="rn-original">
      <summary>How this relates to the neural VM</summary>
      <p>The browser runs the original WebAssembly directly. The saved benchmark checked that the VisuaML executor, which uses fixed routing and arithmetic operators, returned the same result and memory as an independent execution of these bytes.</p>
      <p>Archived program SHA-256 <code>{evidence.programSha256}</code></p>
    </details>
  </>;
}
