import { memo, useEffect, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { evidence } from './sudokuWasm';
import type { SudokuSample, SudokuTraceMessage, SudokuTraceRequest } from './sudokuTrace.worker';

const integers = new Intl.NumberFormat('en-US');
const instructionActions: Record<string, string> = {
  block: 'Enter a group of instructions.', loop: 'Enter a loop.', if: 'Choose a path using the top value on the stack.',
  br: 'Jump to another part of the program.', br_if: 'Check whether to jump or keep going.', return: 'Finish and return the result.',
  'local.get': 'Copy a saved value onto the stack.', 'local.set': 'Save the top value in a slot.',
  'i32.load': 'Read a number from memory.', 'i32.store': 'Write a number to memory.', 'i32.const': 'Put a number on the stack.',
  'i32.eqz': 'Check whether a number is zero.', 'i32.lt_s': 'Check whether the first number is smaller.',
  'i32.gt_s': 'Check whether the first number is larger.', 'i32.add': 'Add two numbers.',
  'i32.sub': 'Subtract the top number from the one below it.', 'i32.mul': 'Multiply two numbers.',
};

const LiveBoard = memo(function LiveBoard({ grid, givens, previous, move, reduced }: {
  grid: string; givens: string; previous: string; move?: SudokuSample['move']; reduced: boolean | null;
}) {
  return <div className="nms-live-board" role="table" aria-label="Current Sudoku board">
    {Array.from({ length: 9 }, (_, row) => <div key={row} className="nms-live-row" role="row">
      {Array.from({ length: 9 }, (_, column) => {
        const index = row * 9 + column;
        const digit = grid[index];
        const given = givens[index] !== '0';
        const changed = previous[index] !== digit;
        return <span key={column} role="cell" data-given={given} data-active={move?.cell === index}
          data-change={changed ? digit === '0' ? 'undo' : 'write' : undefined}
          aria-label={`Row ${row + 1}, column ${column + 1}: ${digit === '0' ? 'empty' : digit}`}>
          {digit !== '0' ? digit : ''}
        </span>;
      })}
    </div>)}
    {move && !reduced && <motion.div key={move.at} className="nms-board-pulse" data-undo={move.undo} aria-hidden="true"
      style={{ left: `${(move.cell % 9) * 100 / 9}%`, top: `${Math.floor(move.cell / 9) * 100 / 9}%` }}
      initial={{ scale: move.undo ? 1.18 : .73, opacity: .92 }}
      animate={{ scale: move.undo ? .78 : 1.12, opacity: 0 }} transition={{ duration: .38, ease: 'easeOut' }} />}
  </div>;
});

type SearchSample = { at: number; depth: number; undone: number };

function SearchHistory({ history, blanks }: { history: SearchSample[]; blanks: number }) {
  const latest = history.at(-1);
  return <div className="nms-search-history">
    <div><h4>Search depth</h4><span>{latest ? `${Math.max(0, latest.depth)} of ${blanks} empty cells` : 'Waiting to run'}</span></div>
    <div className="nms-search-bars" aria-hidden="true">
      {history.map((sample) => <i key={sample.at} data-undo={sample.undone > 0}
        style={{ height: `${Math.max(4, Math.max(0, sample.depth) / Math.max(1, blanks) * 100)}%` }} />)}
    </div>
    <p className="nms-live-note">Amber marks a moment when the solver took a digit back.</p>
  </div>;
}

type Phase = 'ready' | 'loading' | 'running' | 'pausing' | 'paused' | 'done' | 'stopped' | 'error';

export function SudokuLiveTrace() {
  const [puzzleId, setPuzzle] = useState('escargot');
  const [pace, setPace] = useState<'follow' | 'full'>('follow');
  const [phase, setPhase] = useState<Phase>('ready');
  const [view, setView] = useState<'board' | 'instructions'>('board');
  const [frames, setFrames] = useState<{ previous: string; sample: SudokuSample; history: SearchSample[] }>();
  const [solved, setSolved] = useState(false);
  const [error, setError] = useState('');
  const thread = useRef<Worker | null>(null);
  const reduced = useReducedMotion();
  const puzzle = evidence.puzzles.find((entry) => entry.id === puzzleId) ?? evidence.puzzles[0];
  const busy = phase === 'loading' || phase === 'running' || phase === 'pausing' || phase === 'paused';
  const sample = frames?.sample;
  const mostFrequent = sample?.counts.slice(0, 4) ?? [];
  const lastInstruction = sample?.recent.at(-1);
  const rate = sample && sample.activeMs > 0 ? Math.round(sample.visits * 1000 / sample.activeMs) : undefined;

  useEffect(() => () => thread.current?.terminate(), []);

  function closeWorker() {
    thread.current?.terminate();
    thread.current = null;
  }

  function run() {
    if (thread.current) return;
    setFrames(undefined);
    setError('');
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
        setPhase('running');
      } else if (data.kind === 'paused') {
        setPhase('paused');
      } else if (data.kind === 'error') {
        fail(data.message);
      } else {
        const update = data.sample;
        setFrames((before) => {
          if (before?.sample.visits === update.visits) return { ...before, sample: update };
          const point = { at: update.visits, depth: update.locals[1], undone: update.reversals - (before?.sample.reversals ?? 0) };
          return { previous: before?.sample.grid ?? puzzle.givens, sample: update, history: [...(before?.history ?? []).slice(-31), point] };
        });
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
    ready: 'Ready', loading: 'Loading the solver', running: pace === 'follow' ? 'Executing live' : 'Executing at full speed',
    pausing: 'Waiting for the next checkpoint', paused: 'Paused between batches',
    done: solved ? 'Solved · memory verified' : 'No solution · memory verified',
    stopped: 'Stopped', error: 'Trace failed',
  }[phase];

  return <figure className="nms-figure nms-live" aria-labelledby="nms-live-title">
    <div className="nms-figure-header">
      <figcaption id="nms-live-title">Sudoku on the neural machine</figcaption>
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
        {busy && pace === 'follow' && phase !== 'loading' && <button type="button" disabled={phase === 'pausing'} onClick={pauseOrResume}>{phase === 'paused' ? 'Resume Sudoku' : 'Pause Sudoku'}</button>}
        {busy && <button type="button" onClick={() => { closeWorker(); setPhase('stopped'); }}>Stop</button>}
      </div>
    </div>
    <div className="nms-live-meters">
      <div className="nms-live-total">
        <span>Instructions executed</span>
        <strong data-visit-count={sample?.visits ?? 0}>{integers.format(sample?.visits ?? 0)}</strong>
      </div>
      <dl>
        <div><dt>Instructions / second</dt><dd data-instructions-per-second={rate}>{rate === undefined ? '—' : integers.format(rate)}</dd><small>While executing</small></div>
        <div><dt>Digits placed</dt><dd data-writes={sample?.writes ?? 0}>{integers.format(sample?.writes ?? 0)}</dd></div>
        <div><dt>Digits taken back</dt><dd data-reversals={sample?.reversals ?? 0}>{integers.format(sample?.reversals ?? 0)}</dd></div>
      </dl>
    </div>
    <div className="nms-live-view" aria-label="Trace view">
      <button type="button" aria-pressed={view === 'board'} onClick={() => setView('board')}>Board</button>
      <button type="button" aria-pressed={view === 'instructions'} onClick={() => setView('instructions')}>Instructions &amp; memory</button>
    </div>
    <div className="nms-live-panels" data-view={view}>
      <div className="nms-live-board-panel">
        <h3>Solver’s board</h3>
        <LiveBoard grid={sample?.grid ?? puzzle.givens} givens={puzzle.givens} previous={frames?.previous ?? puzzle.givens}
          move={sample?.move} reduced={reduced} />
        <p className="nms-live-move" data-undo={sample?.move?.undo}>
          {sample?.move ? `${sample.move.undo ? 'Took back' : 'Placed'} ${sample.move.digit} · row ${Math.floor(sample.move.cell / 9) + 1}, column ${sample.move.cell % 9 + 1}`
            : 'The starting clues are on the board.'}
        </p>
        <SearchHistory history={frames?.history ?? []} blanks={sample?.locals[0] ?? 0} />
      </div>
      <div className="nms-sudoku-memory">
        <h3>What it remembers</h3>
        <dl>
          <div><dt>Stack <small>(top at right)</small></dt><dd data-sudoku-stack>{sample?.stack.length ? sample.stack.join(' · ') : 'Empty'}</dd></div>
          <div><dt>Saved slots <small>(0–4)</small></dt><dd data-sudoku-locals>{sample?.locals.join(' · ') ?? '—'}</dd></div>
          <div><dt>Last memory access</dt><dd data-sudoku-memory>{sample?.memory ? `${sample.memory.kind === 'read' ? 'Read' : 'Wrote'} ${sample.memory.value} at byte ${integers.format(sample.memory.address)}` : '—'}</dd></div>
        </dl>
        <div className="nms-memory-route" data-kind={sample?.memory?.kind}>
          <div><span>Memory address</span><strong>{sample?.memory ? integers.format(sample.memory.address) : '—'}</strong></div>
          <span className="nms-memory-wire" aria-hidden="true">
            {sample?.memory && !reduced && <motion.i key={`${sample.memory.address}/${sample.memory.commit}/${sample.memory.kind}`}
              initial={{ insetInlineStart: '0%', opacity: .8 }} animate={{ insetInlineStart: '100%', opacity: [0, 1, 0] }}
              transition={{ duration: .24, ease: 'easeOut' }} />}
          </span>
          <div><span>{sample?.memory?.kind === 'write' ? 'New write' : 'Latest write'}</span><strong data-memory-commit={sample?.memory?.commit}>
            {sample?.memory ? sample.memory.commit ? `#${integers.format(sample.memory.commit)}` : 'Starting page' : '—'}
          </strong></div>
          <div><span>Value</span><strong>{sample?.memory?.value ?? '—'}</strong></div>
        </div>
        <p className="nms-live-note">The machine has recorded {integers.format(sample?.memoryCommits ?? 0)} writes to this page. A read selects the most recent write to its address.</p>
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
        <p className="nms-live-note nms-sudoku-action">{lastInstruction ? instructionActions[lastInstruction.opcode] : 'The highlighted line is the latest instruction in each sample.'}</p>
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
        <p>The executor counts each instruction it runs, excluding the <code>else</code> and <code>end</code> delimiters. The rate divides that count by time spent executing batches. It excludes startup, pauses between batches, display updates, and the final memory check. Follow mode gives you time to read each sample. Full speed skips those pauses.</p>
      </details>
    </div>
  </figure>;
}
