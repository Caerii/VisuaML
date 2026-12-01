import { useEffect, useId, useRef, useState } from 'react';
import { AnimatePresence, MotionConfig, motion, useReducedMotion } from 'framer-motion';
import { Link, useSearchParams } from 'react-router-dom';
import { Forecast } from './Forecast';
import { PythonEditor } from './PythonEditor';
import { ReplayFigure, type ReplayTrack } from './ReplayFigure';
import type { SignalMap } from './ReplaySignalMap';
import { ModelDecompositionReplay, NeuralMachineReplay } from './ReplayDemos';
import { SudokuReplay } from './SudokuReplay';
import { replayGroups, replayLessons, type ReplayLesson } from './replayLessons';
import type { KernelResult } from './replayKernel.worker';
import { useReplayKernel, useReplayRuntime } from './useReplayKernel';
import './replayNotebook.css';

interface Comparison {
  headers: string[];
  rows: string[][];
}

interface CellRun {
  result: KernelResult;
  count: number;
  inputs: (string | undefined)[];
}

const traceMotion = { type: 'spring', stiffness: 420, damping: 38 } as const;

function parseTracks(json: string): ReplayTrack[] {
  if (!json) return [];
  try {
    const data: unknown = JSON.parse(json);
    if (!Array.isArray(data)) return [];
    return data.filter((track) => typeof track?.label === 'string' && Array.isArray(track.values)
      && track.values.every((value: unknown) => typeof value === 'string'));
  } catch {
    return [];
  }
}

function parseSignalMap(json: string): SignalMap | undefined {
  if (!json) return;
  try {
    const map = JSON.parse(json) as SignalMap;
    const { width, height, gate, watch, walls, opened, closed } = map;
    const size = width * height;
    if (![width, height].every((n) => Number.isInteger(n) && n > 0 && n <= 32) ||
      ![gate, watch].every((n) => Number.isInteger(n) && n >= 0 && n < size)) return;
    const frame = (bits: unknown) => typeof bits === 'string' && bits.length === size && /^[01]+$/.test(bits);
    if (!frame(walls) || ![opened, closed].every((frames) => Array.isArray(frames) && frames.length > 0 && frames.every(frame))) return;
    return map;
  } catch {
    return;
  }
}

function parseComparison(json: string): Comparison | undefined {
  if (!json) return;
  try {
    const data = JSON.parse(json);
    if (Array.isArray(data?.headers) && data.headers.every((value: unknown) => typeof value === 'string') &&
      Array.isArray(data.rows) && data.rows.every((row: unknown) => Array.isArray(row) &&
        row.every((value: unknown) => typeof value === 'string'))) return data;
  } catch {
    return;
  }
}

function ComparisonTable({ comparison }: { comparison: Comparison }) {
  const { headers, rows } = comparison;
  const changed = headers.map((_, index) => index > 0 && new Set(rows.map((row) => row[index])).size > 1);
  return <div className="rn-comparison">
    <table aria-label="Compare the runs">
      <thead><tr>{headers.map((header, index) => <th key={index} scope="col" data-changed={changed[index]}>{header}</th>)}</tr></thead>
      <tbody>{rows.map((row, index) => <tr key={index}>{headers.map((_, column) =>
        column === 0 ? <th key={column} scope="row">{row[column]}</th> :
          <td key={column} data-changed={changed[column]}>{row[column] ?? '—'}</td>
      )}</tr>)}</tbody>
    </table>
  </div>;
}

function Trace({ tracks, figure, map }: { tracks: ReplayTrack[]; figure?: ReplayLesson['figure']; map?: SignalMap }) {
  const marker = useId();
  const length = Math.max(...tracks.map((track) => track.values.length));
  const [selected, setStep] = useState(0);
  const step = Math.max(0, Math.min(selected, length - 1));
  const [playing, setPlaying] = useState(false);
  const reducedMotion = useReducedMotion();
  const scope = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!playing || step >= length - 1) return;
    const timer = setTimeout(() => setStep(step + 1), 620);
    return () => clearTimeout(timer);
  }, [length, playing, step]);

  useEffect(() => {
    const panel = scope.current;
    const active = panel?.querySelector<HTMLElement>('button[aria-current="step"]');
    if (!panel || !active) return;
    const item = active.getBoundingClientRect();
    const view = panel.getBoundingClientRect();
    if (item.right > view.right || item.left < view.left) {
      panel.scrollLeft += item.left - view.left - view.width / 2 + item.width / 2;
    }
  }, [step]);

  if (!length) return <p className="rn-empty">The selected run has no recorded steps.</p>;
  const active = playing && step < length - 1;
  const showControls = !figure || (figure.kind !== 'bars' && length > 1);
  const first = figure?.startAt ?? 1;
  function selectStep(index: number) {
    setPlaying(false);
    setStep(index);
  }
  return <div className="rn-trace">
    {figure && <ReplayFigure spec={figure} tracks={tracks} step={step} onStep={selectStep} map={map} />}
    {showControls && <div className="rn-trace-toolbar">
      {figure ? <label className="rn-scrub">{map ? 'World step' : 'Observation'}
        <input type="range" min={first} max={first + length - 1} value={step + first} onChange={(event) => selectStep(Number(event.target.value) - first)} />
      </label> : <strong>Compare step by step</strong>}
      <div>
        <button type="button" onClick={() => {
          if (active) setPlaying(false);
          else {
            if (step >= length - 1) setStep(0);
            setPlaying(true);
          }
        }} disabled={length < 2}>{active ? 'Pause' : 'Play'}</button>
        <button type="button" disabled={step === 0} aria-label="Previous step" onClick={() => { setPlaying(false); setStep(step - 1); }}>‹</button>
        <button type="button" disabled={step === length - 1} aria-label="Next step" onClick={() => { setPlaying(false); setStep(step + 1); }}>›</button>
      </div>
    </div>}
    {showControls && <p className="rn-trace-summary" aria-live={active ? 'off' : 'polite'}>
      {first === 0 ? `Step ${step} of ${length - 1}` : `${step + 1} of ${length}`} · {tracks.map((track) => `${track.label}: ${track.values[step] ?? 'no observation recorded'}`).join(' · ')}
    </p>}
    <details className="rn-recorded-steps" open={figure ? undefined : true}>
      <summary>Read the recorded values</summary>
      <div className="rn-trace-scroll" ref={scope}>
      <div className="rn-grid" role="table" aria-label="Recorded sequence" style={{ gridTemplateColumns: `minmax(7.5rem, max-content) repeat(${length}, minmax(3.25rem, max-content))` }}>
        <div role="row" className="rn-trace-row rn-trace-head">
          <span role="columnheader">Step</span>
          {Array.from({ length }, (_, index) => <div className="rn-step-heading" role="columnheader" key={index}>
            <button type="button" aria-current={step === index ? 'step' : undefined} aria-label={`Show step ${index + first}`}
              onClick={() => { setPlaying(false); setStep(index); }}>{index + first}
              {step === index && <motion.span layoutId={marker} className="rn-trace-active" transition={reducedMotion ? { duration: 0 } : traceMotion} />}
            </button>
          </div>)}
        </div>
        {tracks.map((track) => <div role="row" className="rn-trace-row" key={track.label}>
          <span role="rowheader" className="rn-track-label">{track.label}</span>
          {Array.from({ length }, (_, index) => <span role="cell" key={index} data-active={step === index} data-value={track.values[index]}>{track.values[index] ?? '—'}</span>)}
        </div>)}
      </div>
      </div>
    </details>
  </div>;
}

function CellOutput({ entry, figure }: { entry: CellRun; figure?: ReplayLesson['figure'] }) {
  const { result } = entry;
  const tracks = parseTracks(result.trace);
  const comparison = parseComparison(result.comparison);
  const map = parseSignalMap(result.map);
  const reducedMotion = useReducedMotion();
  return <motion.div className="rn-output" initial={reducedMotion ? false : { opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: reducedMotion ? 0 : .18 }}>
    <div className="rn-output-label" data-error={Boolean(result.error)} aria-live="polite">{result.error ? 'Python error' : `Output [${entry.count}]`}</div>
    {result.stdout && <pre>{result.stdout.trimEnd()}</pre>}
    {result.value && <pre>{result.value}</pre>}
    {result.stderr && <pre className="rn-error">{result.stderr.trimEnd()}</pre>}
    {result.error && <pre className="rn-error" role="alert">{result.error}</pre>}
    {comparison && <ComparisonTable comparison={comparison} />}
    {tracks.length > 0 && (comparison && !figure
      ? <details className="rn-recorded-steps"><summary>Show the recorded steps</summary><Trace tracks={tracks} /></details>
      : <Trace tracks={tracks} figure={figure} map={map} />)}
    {!result.stdout && !result.value && !result.error && !result.stderr && !tracks.length && !comparison && <p className="rn-empty">Cell ran without output.</p>}
  </motion.div>;
}

function readDraft(key: string, cellCount: number): string[] | undefined {
  try {
    const draft: unknown = JSON.parse(sessionStorage.getItem(key) ?? 'null');
    if (Array.isArray(draft) && draft.length >= cellCount && draft.every((item) => typeof item === 'string')) return draft;
  } catch {
    // Storage can be unavailable in a browser session.
  }
}

function Notebook({ lesson }: { lesson: ReplayLesson }) {
  const draftName = lesson.id || 'forecast';
  const draftKey = `visuaml.replay.v2.${draftName}`;
  const [code, setCode] = useState(() => readDraft(draftKey, lesson.cells.length) ?? lesson.cells.map((cell) => cell.code));
  const [earlierDraft, setEarlierDraft] = useState(() => readDraft(`visuaml.replay.v1.${draftName}`, lesson.cells.length));
  const [results, setResults] = useState<Record<number, CellRun>>({});
  const [busy, setBusy] = useState<number>();
  const [status, setStatus] = useState('Python starts on first run');
  const [showCode, setShowCode] = useState(false);
  const generation = useRef(0);
  const count = useRef(0);
  const active = useRef(false);
  const record = useRef<string | undefined>(undefined);
  const hasRecord = useRef(false);
  const executed = useRef<(string | undefined)[]>([]);
  const editors = useRef<(HTMLDivElement | null)[]>([]);
  const { run, dispose } = useReplayKernel();
  useEffect(() => () => { generation.current++; }, []);
  useEffect(() => {
    try {
      sessionStorage.setItem(draftKey, JSON.stringify(code));
    } catch {
      // The notebook still works when browser storage is disabled.
    }
  }, [code, draftKey]);

  function reset(stopped: boolean) {
    generation.current++;
    dispose(stopped ? 'Stopped by the notebook.' : 'Kernel reset.');
    active.current = false;
    hasRecord.current = false;
    count.current = 0;
    executed.current = [];
    setBusy(undefined);
    setResults({});
    setStatus(stopped ? 'Stopped · Python state cleared' : 'Python restarted · run cells from the top');
  }

  async function execute(indexes: number[], sources = code) {
    if (active.current) return;
    active.current = true;
    const execution = generation.current;
    setBusy(indexes[0]);
    setStatus(count.current === 0 ? 'Starting Python…' : 'Running Python…');
    try {
      if (lesson.source && record.current === undefined) {
        const response = await fetch(lesson.source);
        if (!response.ok) throw new Error('The saved replay could not be loaded.');
        record.current = await response.text();
      }
      for (const index of indexes) {
        if (execution !== generation.current) return;
        setBusy(index);
        const result = await run(sources[index], hasRecord.current ? undefined : record.current);
        if (execution !== generation.current) return;
        hasRecord.current = result.ready;
        executed.current[index] = sources[index];
        const entry = { result, count: ++count.current, inputs: Array.from({ length: index + 1 }, (_, position) => executed.current[position]) };
        setResults((previous) => ({ ...previous, [index]: entry }));
        if (result.error) {
          setStatus(result.ready ? 'Cell stopped with a Python error' : 'Python could not start · retry the cell');
          return;
        }
      }
      setStatus('Python ready');
    } catch (error) {
      if (execution === generation.current) {
        hasRecord.current = false;
        executed.current = [];
        setStatus(error instanceof Error ? error.message : 'The cell could not run.');
      }
    } finally {
      if (execution === generation.current) {
        active.current = false;
        setBusy(undefined);
      }
    }
  }

  function edit(index: number, value: string) {
    setCode((previous) => previous.map((item, position) => position === index ? value : item));
  }

  const running = busy !== undefined;
  const preset = lesson.preset;
  const presetCell = preset.cell ?? 0;
  const original = lesson.cells[presetCell].code;
  const alternate = original.split('\n').map((line) => line === preset.before ? preset.after : line).join('\n');
  const isAlternate = alternate !== original && code[presetCell] === alternate;
  const usePreset = alternate !== original && (code[presetCell] === original || isAlternate);

  return <section className="rn-notebook" aria-label="Python notebook" data-editing={showCode}>
    <div className="rn-toolbar">
      <div className="rn-tools">
        <button className="rn-primary" type="button" disabled={running} onClick={() => void execute(code.map((_, index) => index))}> <span aria-hidden="true">▶</span> Run notebook</button>
        <button type="button" className="rn-quiet" aria-pressed={showCode} onClick={() => setShowCode((previous) => !previous)}>{showCode ? 'Hide Python' : 'Show Python'}</button>
        {running && <button type="button" onClick={() => reset(true)}>Stop</button>}
        {showCode && !running && <>
          <button type="button" className="rn-quiet" title="Clear variables and results while keeping your code" onClick={() => reset(false)}>Restart Python</button>
          <button type="button" className="rn-quiet" onClick={() => setCode((previous) => [...previous, '# Try a prediction here\n'])}>+ Add a cell</button>
          {earlierDraft && <button type="button" className="rn-quiet" onClick={() => {
            reset(false);
            setCode(earlierDraft);
            setEarlierDraft(undefined);
          }}>Load earlier Python draft</button>}
        </>}
      </div>
      <span className="rn-kernel" role="status" hidden={!running && !showCode && !Object.keys(results).length && status === 'Python starts on first run'}>{status}</span>
    </div>
    {showCode && <p className="rn-kernel-note">Start at the top. A value you set in one cell can be used in the next. Shift+Enter runs the cell you’re editing.</p>}
    {code.map((source, index) => {
      const cell = lesson.cells[index];
      const entry = results[index];
      if (!showCode && !entry && busy !== index) return null;
      const edited = entry && (entry.inputs.some((input, position) => input !== code[position]) ||
        Object.entries(results).some(([position, result]) => Number(position) < index && result.count > entry.count));
      return <section className="rn-cell" key={index} aria-labelledby={`rn-cell-${index}`} aria-busy={busy === index}>
        <div className="rn-cell-title">
          <div><h2 id={`rn-cell-${index}`}>{cell?.title ?? 'Experiment in Python'}</h2>
            {cell && <p>{cell.note}</p>}</div>
          {showCode && <button type="button" disabled={running} onClick={() => void execute([index])} aria-label={`Run cell ${index + 1}`}>
            <span aria-hidden="true">▶</span> {busy === index ? 'Running…' : 'Run cell'}</button>}
        </div>
        {showCode && <div className="rn-editor" ref={(element) => { editors.current[index] = element; }}>
          <div className="rn-editor-top"><span>Python · Cell {index + 1} {entry ? `[${entry.count}]` : ''}</span>
            {cell && source !== cell.code && <button type="button" disabled={running} onClick={() => edit(index, cell.code)}>Restore example code</button>}
            {!cell && <button type="button" disabled={running} title="Remove this cell and restart Python" onClick={() => {
              reset(false);
              setCode((previous) => previous.filter((_, position) => position !== index));
            }}>Remove cell</button>}
          </div>
          <PythonEditor value={source} label={`Python code for cell ${index + 1}`} locked={running}
            onChange={(value) => edit(index, value)}
            onRun={() => {
              if (active.current) return;
              void execute([index]);
              editors.current[index + 1]?.querySelector<HTMLElement>('.cm-content')?.focus();
            }} />
        </div>}
        {edited && <p className="rn-stale">Code changed. Run the edited cells and any cells that depend on them.</p>}
        {entry && <CellOutput entry={entry} figure={index === lesson.cells.length - 1 ? lesson.figure : undefined} />}
        {entry && !entry.result.error && !edited && index === lesson.cells.length - 1 &&
          lesson.cells.every((item, position) => entry.inputs[position] === item.code || (position === presetCell && entry.inputs[position] === alternate)) &&
          <div className="rn-explain"><p>{entry.inputs[presetCell] === alternate ? preset.interpretation : lesson.interpretation}</p></div>}
      </section>;
    })}
    {(results[lesson.cells.length - 1] || showCode) && <section className="rn-challenge">
      <p>{lesson.challenge}</p>
      {usePreset && <button type="button" disabled={running} onClick={() => {
        const sources = code.map((item, index) => index === presetCell ? (isAlternate ? original : alternate) : item);
        setCode(sources);
        void execute(sources.map((_, index) => index), sources);
      }}>{isAlternate ? preset.returnLabel : preset.label}</button>}
      {!showCode && !usePreset && <button className="rn-quiet" type="button" onClick={() => setShowCode(true)}>Edit Python</button>}
    </section>}
  </section>;
}

function OriginalReplay({ lesson }: { lesson: ReplayLesson }) {
  const [open, setOpen] = useState(false);
  return <details className="rn-original" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>Original experiment and data</summary>
    <div className="rn-tools">
      {lesson.id && <a href={`/replay-lab/${lesson.id}`} target="_blank" rel="noreferrer">Open separately ↗</a>}
      {lesson.source && <a href={lesson.source} download>Download saved data ↓</a>}
    </div>
    {open && (lesson.id
      ? <iframe className="vm-iframe" title={lesson.original} src={`/replay-lab/${lesson.id}`} />
      : <Forecast />)}
  </details>;
}

const featured = [
  { id: 'sudoku', title: 'Solve Sudoku with the same machine', Demo: SudokuReplay },
  { id: 'neural-machine', title: 'Replay a fixed neural machine', Demo: NeuralMachineReplay },
  { id: 'model-decomposition', title: 'Explain a layer’s output', Demo: ModelDecompositionReplay },
];

export default function ReplayNotebook() {
  useReplayRuntime();
  const [query, setQuery] = useSearchParams();
  const requested = query.get('lab') ?? '';
  const demo = featured.find((item) => item.id === requested);
  const lesson = replayLessons.find((item) => item.id === requested) ?? replayLessons[0];
  const reducedMotion = useReducedMotion();
  useEffect(() => { window.scrollTo({ top: 0, behavior: 'instant' }); }, [requested]);
  return <MotionConfig reducedMotion="user">
    <main className="rn-page">
      <header className="rn-header">
        <div>
          <h1>Replay notebooks</h1>
          <p>Replay a decision, find the first wrong step, or check what an optimization saved.</p>
        </div>
        <Link to="/library">Python library ↗</Link>
      </header>
      <div className="rn-layout">
        <aside className="rn-sidebar">
          <label className="rn-mobile-picker">Choose a notebook
            <select value={demo?.id ?? lesson.id} onChange={(event) => setQuery(event.target.value ? { lab: event.target.value } : {})}>
              <optgroup label="Run a machine or explain a model">
                {featured.map((item) => <option key={item.id} value={item.id}>{item.title}</option>)}
              </optgroup>
              {replayGroups.map((group) => <optgroup key={group.title} label={group.title}>
                {group.lessons.map((item) => <option key={item.id} value={item.id}>{item.title}</option>)}
              </optgroup>)}
            </select>
          </label>
          <nav aria-label="Replay notebooks">
            <details open>
              <summary>Run a machine or explain a model</summary>
              {featured.map((item) => <Link key={item.id} to={`?lab=${item.id}`} aria-current={demo === item ? 'page' : undefined}>
                {demo === item && <motion.span layoutId="notebook-location" transition={reducedMotion ? { duration: 0 } : traceMotion} />}
                {item.title}
              </Link>)}
            </details>
            {replayGroups.map((group) => <details key={group.title} open={!demo && group.lessons.includes(lesson)}>
            <summary>{group.title}</summary>
            {group.lessons.map((item) => <Link key={item.id} to={item.id ? `?lab=${item.id}` : '/replay'} aria-current={!demo && lesson.id === item.id ? 'page' : undefined}>
              {!demo && lesson.id === item.id && <motion.span layoutId="notebook-location" transition={reducedMotion ? { duration: 0 } : traceMotion} />}
              {item.title}
            </Link>)}
          </details>)}</nav>
        </aside>
        <div className="rn-lesson">
          <AnimatePresence initial={false} mode="wait">
            <motion.div key={demo?.id ?? lesson.id} initial={reducedMotion ? false : { opacity: 0, y: 5 }} animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }} transition={{ duration: reducedMotion ? 0 : .16 }}>
              {demo ? <demo.Demo /> : <>
              <header className="rn-lesson-intro">
                {!lesson.source && <p className="rn-eyebrow">Small Python simulation</p>}
                <h2>{lesson.question}</h2>
                <p>{lesson.context}</p>
              </header>
              <Notebook lesson={lesson} />
              <OriginalReplay lesson={lesson} />
              </>}
            </motion.div>
          </AnimatePresence>
        </div>
      </div>
    </main>
  </MotionConfig>;
}
