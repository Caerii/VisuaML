import { useEffect, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { evidence } from './sudokuWasm';
import type { SudokuSample, SudokuTraceMessage, SudokuTraceRequest } from './sudokuTrace.worker';

const integers = new Intl.NumberFormat('en-US');

function LiveBoard({ grid, givens, previous }: { grid: string; givens: string; previous: string }) {
  return <div className="nms-live-board" role="table" aria-label="Current Sudoku board">
    {Array.from({ length: 9 }, (_, row) => <div key={row} className="nms-live-row" role="row">
      {Array.from({ length: 9 }, (_, column) => {
        const index = row * 9 + column;
        const digit = grid[index];
        const given = givens[index] !== '0';
        const changed = previous[index] !== digit;
        return <span key={column} role="cell" data-given={given} data-change={changed ? digit === '0' ? 'undo' : 'write' : undefined}
          aria-label={`Row ${row + 1}, column ${column + 1}: ${digit === '0' ? 'empty' : digit}`}>
          {digit !== '0' ? digit : ''}
        </span>;
      })}
    </div>)}
  </div>;
}

type Phase = 'ready' | 'loading' | 'running' | 'pausing' | 'paused' | 'done' | 'stopped' | 'error';

export function SudokuLiveTrace() {
  const [puzzleId, setPuzzle] = useState('escargot');
  const [pace, setPace] = useState<'follow' | 'full'>('follow');
  const [phase, setPhase] = useState<Phase>('ready');
  const [view, setView] = useState<'board' | 'instructions'>('board');
  const [paced, setPaced] = useState(false);
  const [frames, setFrames] = useState<{ previous: string; sample: SudokuSample }>();
  const [solved, setSolved] = useState(false);
  const [error, setError] = useState('');
  const thread = useRef<Worker | null>(null);
  const reduced = useReducedMotion();
  const puzzle = evidence.puzzles.find((entry) => entry.id === puzzleId) ?? evidence.puzzles[0];
  const busy = phase === 'loading' || phase === 'running' || phase === 'pausing' || phase === 'paused';
  const sample = frames?.sample;
  const mostFrequent = sample?.counts.slice(0, 4) ?? [];

  useEffect(() => () => thread.current?.terminate(), []);

  function closeWorker() {
    thread.current?.terminate();
    thread.current = null;
  }

  function run() {
    if (thread.current) return;
    setFrames(undefined);
    setError('');
    setPaced(false);
    setPhase('loading');
    const worker = new Worker(new URL('./sudokuTrace.worker.ts', import.meta.url), { type: 'module' });
    thread.current = worker;

    function fail(message: string) {
      setError(message);
      setPhase('error');
      closeWorker();
    }
    worker.onmessage = ({ data }: MessageEvent<SudokuTraceMessage>) => {
      if (thread.current !== worker) return;
      if (data.kind === 'ready') {
        setPaced(data.paced);
        setPhase('running');
      } else if (data.kind === 'paused') {
        setPhase('paused');
      } else if (data.kind === 'error') {
        fail(data.message);
      } else {
        const update = data.sample;
        setFrames((before) => ({ previous: before?.sample.grid ?? puzzle.givens, sample: update }));
        if (data.kind === 'done') {
          setSolved(data.solved);
          setPhase('done');
          closeWorker();
        }
      }
    };
    worker.onerror = () => fail('The Sudoku worker could not run.');
    worker.postMessage({ kind: 'run', puzzle, pace } satisfies SudokuTraceRequest);
  }

  function pauseOrResume() {
    const next = phase === 'paused' ? 'resume' : 'pause';
    thread.current?.postMessage({ kind: next } satisfies SudokuTraceRequest);
    setPhase(next === 'pause' ? 'pausing' : 'running');
  }

  const status = {
    ready: 'Ready', loading: 'Preparing WASM', running: paced ? 'Executing live' : 'Executing unpaced',
    pausing: 'Waiting for the next checkpoint', paused: 'Paused between batches',
    done: solved ? 'Solved · memory verified' : 'No solution · memory verified',
    stopped: 'Stopped', error: 'Trace failed',
  }[phase];

  return <figure className="nms-figure nms-live" aria-labelledby="nms-live-title">
    <div className="nms-figure-header">
      <figcaption id="nms-live-title">The search inside the solver</figcaption>
      <span className="nms-live-status" data-busy={phase === 'running'} role="status">{status}</span>
    </div>
    <div className="nms-controls nms-live-controls">
      <label>Puzzle<select aria-label="Live puzzle" value={puzzleId} disabled={busy} onChange={(event) => {
        setPuzzle(event.target.value);
        setFrames(undefined);
        setPhase('ready');
      }}>{evidence.puzzles.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}</option>)}</select></label>
      <label>Speed<select aria-label="Execution speed" value={pace} disabled={busy} onChange={(event) =>
        setPace(event.target.value === 'full' ? 'full' : 'follow')}>
        <option value="follow">Follow live</option><option value="full">Full speed</option>
      </select></label>
      <div className="nms-playback">
        <button type="button" className="nms-primary" onClick={run} disabled={busy}>{phase === 'done' ? 'Run again' : 'Run Sudoku live'}</button>
        {busy && paced && <button type="button" disabled={phase === 'pausing'} onClick={pauseOrResume}>{phase === 'paused' ? 'Resume Sudoku' : 'Pause Sudoku'}</button>}
        {busy && <button type="button" onClick={() => { closeWorker(); setPhase('stopped'); }}>Stop</button>}
      </div>
    </div>
    <div className="nms-live-meters">
      <div className="nms-live-total">
        <span>Instructions executed</span>
        <strong data-visit-count={sample?.visits ?? 0}>{integers.format(sample?.visits ?? 0)}</strong>
      </div>
      <dl>
        <div><dt>Digits placed</dt><dd data-writes={sample?.writes ?? 0}>{integers.format(sample?.writes ?? 0)}</dd></div>
        <div><dt>Digits taken back</dt><dd data-reversals={sample?.reversals ?? 0}>{integers.format(sample?.reversals ?? 0)}</dd></div>
      </dl>
    </div>
    <div className="nms-live-view" aria-label="Trace view">
      <button type="button" aria-pressed={view === 'board'} onClick={() => setView('board')}>Board</button>
      <button type="button" aria-pressed={view === 'instructions'} onClick={() => setView('instructions')}>Instructions</button>
    </div>
    <div className="nms-live-panels" data-view={view}>
      <div className="nms-live-board-panel">
        <h3>Solver’s board</h3>
        <LiveBoard grid={sample?.grid ?? puzzle.givens} givens={puzzle.givens} previous={frames?.previous ?? puzzle.givens} />
        <p className="nms-live-move" data-undo={sample?.move?.undo}>
          {sample?.move ? `${sample.move.undo ? 'Took back' : 'Placed'} ${sample.move.digit} · row ${Math.floor(sample.move.cell / 9) + 1}, column ${sample.move.cell % 9 + 1}`
            : 'The starting clues are on the board.'}
        </p>
        <p className="nms-live-note">Since the previous sample, a blue cell gained a digit and an amber cell lost one.</p>
      </div>
      <div className="nms-live-language">
        <h3>WebAssembly instructions</h3>
        <div className="nms-live-log" aria-label="Most recently executed instructions">
          {sample?.recent.length ? <motion.ol key={sample.visits} initial={reduced ? false : { opacity: .72, y: 2 }}
            animate={{ opacity: 1, y: 0 }} transition={{ duration: reduced ? 0 : .14 }}>
            {sample.recent.map((instruction, index) => <li key={index}>
              <span>{integers.format(sample.visits - sample.recent.length + index + 1)}</span>
              <code>{instruction.opcode}{instruction.operand === undefined ? '' : instruction.opcode.startsWith('i32.lo') || instruction.opcode === 'i32.store'
                ? ` offset=${instruction.operand}` : ` ${instruction.operand}`}</code>
            </li>)}
          </motion.ol> : <p>The last eight instructions will appear here as the solver runs.</p>}
        </div>
        {mostFrequent.length > 0 && <dl className="nms-live-frequency" aria-label="Most frequent instructions so far">
          {mostFrequent.map((entry) => <div key={entry.opcode}>
            <dt><code>{entry.opcode}</code></dt><dd>{integers.format(entry.visits)}</dd>
            <i aria-hidden="true" style={{ width: `${entry.visits / mostFrequent[0].visits * 100}%` }} />
          </div>)}
        </dl>}
      </div>
    </div>
    <div className="nms-live-footer">
      {error && <p role="alert">{error}</p>}
      {phase === 'done' && <p>The result and all 64 KiB of final guest memory match the archived run.</p>}
      <details><summary>How the counts are measured</summary>
        <p>Probes in the original solver’s WebAssembly count each executed opcode and watch the two instructions that write digits to the board. The display samples the actual run. The count excludes the <code>else</code> and <code>end</code> delimiters and the probes themselves. Follow mode yields between batches where the browser supports it. The instrumented run measures search activity.</p>
      </details>
    </div>
  </figure>;
}
