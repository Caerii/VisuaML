import { useEffect, useMemo, useRef, useState } from 'react';
import { MotionConfig, motion, useReducedMotion } from 'framer-motion';
import { Link } from 'react-router-dom';
import { machinePrograms, nativeMachine, programLabels, runMachine } from './neuralMachine';
import type { MachineBenchmark } from './neuralMachineBenchmark.worker';
import { useTimeline } from './useTimeline';
import { SudokuLiveTrace } from './SudokuLiveTrace';
import './neuralMachineStory.css';

function WordStack({ values, previous }: { values: number[]; previous: number[] }) {
  if (!values.length) return <span className="nms-empty">Empty</span>;
  return <>{values.map((value, i) => <span className="nms-word" data-changed={value !== previous[i]} key={i}>{value}</span>)}</>;
}

function MachineFigure() {
  const [programIndex, setProgram] = useState(2);
  const [input, setInput] = useState(3);
  const [native, setNative] = useState<{ key: string; value: number }>();
  const [error, setError] = useState('');
  const reduced = useReducedMotion();
  const program = machinePrograms[programIndex];
  const run = useMemo(() => runMachine(program, input, 'indexed', true), [program, input]);
  const { index, playing, seek, toggle } = useTimeline(run.frames.length + 1, 850);
  const frame = run.frames[index - 1];
  const previous = run.frames[index - 2]?.stack ?? [];
  const current = frame?.stack ?? [];
  const operation = program.instructions[Math.max(0, index - 1)];
  const arithmetic = [[4, 'Add'], [5, 'Subtract'], [6, 'Multiply']] as const;
  const showCandidates = frame && arithmetic.some(([opcode]) => opcode === operation.index);
  const key = `${program.id}/${input}`;
  const nativeResult = native?.key === key ? native.value : undefined;

  useEffect(() => {
    let currentRun = true;
    nativeMachine(program).then((wasm) => {
      if (currentRun) setNative({ key, value: wasm(input) });
    }).catch(() => {
      if (currentRun) setError('The browser could not run the independent WASM check.');
    });
    return () => { currentRun = false; };
  }, [input, key, program]);

  return <figure className="nms-figure nms-machine" aria-labelledby="nms-machine-title">
    <div className="nms-figure-header">
      <figcaption id="nms-machine-title">One machine, seven programs</figcaption>
      <span>Instruction-by-instruction inspection</span>
    </div>
    <div className="nms-controls">
      <label>Program<select aria-label="Program" value={programIndex} onChange={(event) => {
        seek(0);
        setError('');
        setProgram(Number(event.target.value));
      }}>{machinePrograms.map((item, i) => <option value={i} key={item.id}>{programLabels[item.id]}</option>)}</select></label>
      <label>Input <span className="nms-range"><input type="range" aria-label="Machine input" min={-128} max={127} value={input} onChange={(event) => {
        seek(0);
        setError('');
        setInput(Number(event.target.value));
      }} /><output>{input}</output></span></label>
      <div className="nms-playback">
        <button type="button" className="nms-primary" onClick={toggle}>{playing ? 'Pause' : 'Play execution'}</button>
        <button type="button" onClick={() => seek(index + 1)} disabled={index >= run.frames.length}>Next instruction</button>
        <button type="button" onClick={() => seek(0)} disabled={index === 0}>Reset</button>
      </div>
    </div>
    <div className="nms-circuit" data-executed={Boolean(frame)}>
      <div className="nms-stage">
        <h3>Program</h3>
        <div className="nms-instructions">
          {program.instructions.map((instruction, i) => <button key={i} type="button" aria-current={index === i + 1 ? 'step' : undefined}
            aria-label={`Execute through instruction ${i + 1}: ${instruction.opcode}`} onClick={() => seek(i + 1)}>
            <span>{String(i + 1).padStart(2, '0')}</span>
            <code>{instruction.opcode}{instruction.argument === null ? '' : ` ${instruction.argument}`}</code>
          </button>)}
        </div>
      </div>
      <div className="nms-gates">
        <div className="nms-gate-core">
          <span>Fixed weights</span>
          {showCandidates ? <div className="nms-candidates" aria-label="Computed arithmetic candidates">
            {arithmetic.map(([opcode, label]) => <div key={opcode} data-selected={opcode === operation.index}>
              <span>{label}</span><code>{frame.candidates[opcode]}</code>
            </div>)}
          </div> : <code>{operation.opcode}</code>}
          <small>{showCandidates ? 'The highlighted value is written' : 'One selected operation'}</small>
        </div>
        <div className="nms-wire" aria-hidden="true">
          {frame && !reduced && <motion.i key={`${key}/${index}`} initial={{ left: 0, opacity: .2 }}
            animate={{ left: '100%', opacity: [0.2, 1, 0] }} transition={{ duration: .42, ease: 'easeOut' }}>
            {showCandidates && <span>{frame.write}</span>}
          </motion.i>}
        </div>
      </div>
      <div className="nms-stage nms-state" aria-live={playing ? 'off' : 'polite'}>
        <h3>Working state</h3>
        <p>Stack before <span className="nms-stack"><WordStack values={previous} previous={previous} /></span></p>
        <p>Stack after <span className="nms-stack"><WordStack values={current} previous={previous} /></span></p>
        <p>Local slots <span className="nms-stack"><WordStack values={frame?.locals ?? [input]} previous={run.frames[index - 2]?.locals ?? [input]} /></span></p>
      </div>
    </div>
    <div className="nms-readout">
      <span>{index ? `Instruction ${index} of ${run.frames.length}` : 'Ready to step'}</span>
      <span>Fixed machine <strong>{run.result}</strong></span>
      <span>Independent WASM <strong>{nativeResult ?? '…'}</strong></span>
      {nativeResult !== undefined && <span className="nms-match" data-match={nativeResult === run.result}>{nativeResult === run.result ? 'Outputs match' : 'Outputs disagree'}</span>}
      {error && <p role="alert">{error}</p>}
    </div>
  </figure>;
}

function BenchmarkFigure() {
  const [result, setResult] = useState<MachineBenchmark>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const worker = useRef<Worker | null>(null);
  const reduced = useReducedMotion();

  useEffect(() => () => { worker.current?.terminate(); }, []);

  function benchmark() {
    if (worker.current) return;
    setError('');
    setBusy(true);
    const thread = new Worker(new URL('./neuralMachineBenchmark.worker.ts', import.meta.url), { type: 'module' });
    worker.current = thread;
    function finish() {
      thread.terminate();
      worker.current = null;
      setBusy(false);
    }
    thread.onmessage = ({ data }: MessageEvent<MachineBenchmark | { error: string }>) => {
      if ('error' in data) setError(data.error);
      else setResult(data);
      finish();
    };
    thread.onerror = () => {
      setError('The measurement worker could not run.');
      finish();
    };
    thread.postMessage('benchmark');
  }

  const largest = result ? Math.max(result.dense, result.indexed, .01) : 1;
  return <figure className="nms-figure nms-benchmark" aria-labelledby="nms-benchmark-title">
    <div className="nms-figure-header"><figcaption id="nms-benchmark-title">Dense routing and indexed routing</figcaption><span>Same programs and inputs</span></div>
    <div className="nms-benchmark-body">
      <p>Run all seven programs on every integer from −128 to 127. The timed runs begin after both paths’ states agree and their outputs match native WebAssembly.</p>
      <button type="button" className="nms-primary" onClick={benchmark} disabled={busy}>{busy ? 'Checking and timing…' : result ? 'Measure again' : 'Measure on this machine'}</button>
      {error && <p role="alert">{error}</p>}
      {result && <div className="nms-benchmark-result" role="status" data-dense={result.dense} data-indexed={result.indexed}>
        <dl className="nms-bars">
          {([['Dense matrix path', result.dense], ['Indexed path', result.indexed]] as const).map(([label, duration], i) => <div key={label}>
            <dt>{label}</dt>
            <dd><div className="nms-bar-track"><motion.div data-indexed={i === 1} initial={reduced ? false : { width: 0 }}
              animate={{ width: `${duration / largest * 100}%` }} transition={{ duration: reduced ? 0 : .45, ease: 'easeOut' }} /></div>
              <span>{duration.toFixed(2)} ms</span></dd>
          </div>)}
        </dl>
        <p><strong>{result.inputs.toLocaleString('en-US')} runs and {result.states.toLocaleString('en-US')} state comparisons agreed.</strong> Bars show median time per full batch across {result.samples} warmed pairs.</p>
      </div>}
      <details>
        <summary>What the timer includes</summary>
        <p>Both paths evaluate the same arithmetic candidates and check the exact-integer bounds. The timer covers batch execution in a browser worker. Preparation, trace capture, the native WASM checks, and rendering are outside the timer. The dense baseline uses literal JavaScript matrix arithmetic.</p>
      </details>
    </div>
  </figure>;
}

const chapters = [
  ['sudoku', 'Watch the solver run'],
  ['program', 'Change the program'],
  ['routing', 'Remove redundant work'],
] as const;

export default function NeuralMachineStory() {
  return <MotionConfig reducedMotion="user"><main className="nms-page">
    <header className="nms-hero">
      <p className="nms-kicker">VisuaML Research</p>
      <h1>A program changes.<br />The weights stay put.</h1>
      <p className="nms-deck">Watch a Sudoku solver try a digit, hit a dead end, and undo the move. Then inspect the instructions and see which parts of the machine can do the same work more cheaply.</p>
      <div className="nms-hero-links">
        <a href="#sudoku" className="nms-jump">Watch Sudoku run <span aria-hidden="true">↓</span></a>
        <a href="#program">Try the machine</a>
      </div>
    </header>

    <div className="nms-body">
      <nav className="nms-toc" aria-label="Article sections">
        {chapters.map(([id, title]) => <a key={id} href={`#${id}`}>{title}</a>)}
      </nav>
      <article>
        <section id="sudoku" aria-labelledby="nms-sudoku-title">
          <div className="nms-prose">
            <h2 id="nms-sudoku-title">Watch a solver change its mind.</h2>
            <p>A hard Sudoku can look nearly solved when a single cell runs out of legal digits. The solver backs up, removes a guess, and tries another. Run the original solver with probes and watch its board and instruction count change together.</p>
          </div>
          <SudokuLiveTrace />
          <div className="nms-prose">
            <p>Compare AI Escargot with Classic. The solver executes the same program on both boards. What changes is how often it has to try a digit and take it back. The live figure runs instrumented WebAssembly, and the archived VisuaML run supplies the result and memory check. <Link to="/replay?lab=sudoku">Open the original WASM demo ↗</Link></p>
          </div>
        </section>
        <section id="program" aria-labelledby="nms-program-title">
          <div className="nms-prose">
            <h2 id="nms-program-title">Swap the program. Watch what moves.</h2>
            <p>Start with 3. The program copies it twice, multiplies the two copies, then subtracts 3. Change the program to <em>Test for zero</em> and run it again. The input stays the same, but the instruction sequence and the result change.</p>
          </div>
          <MachineFigure />
          <div className="nms-prose">
            <p>The stack is temporary storage. An instruction can place a value on it, combine the top two values, or remove one. A separate set of slots holds values that instructions can reuse. The figure shows both kinds of state after each instruction.</p>
            <p>The fixed machine computes several candidate results each step. The current instruction supplies a selector with one active entry, which lets one candidate through. A second selector directs the write to the right stack slot. The browser computes these transitions and checks the final answer against the original WASM bytes.</p>
          </div>
        </section>

        <section id="routing" aria-labelledby="nms-routing-title">
          <div className="nms-prose">
            <h2 id="nms-routing-title">If only one route is open, go straight to it.</h2>
            <p>Imagine selecting line 5 by multiplying every line by zero except line 5, which you multiply by one. Reading line 5 directly gives exactly the same value. In this machine, the program counter, stack position, and instruction selectors all have this structure.</p>
            <p>We implemented both paths. The dense path performs the matrix operations. The indexed path reads only the selected entries and writes only the selected slots. Use the benchmark to see what that change buys on your machine.</p>
          </div>
          <BenchmarkFigure />
          <div className="nms-prose">
            <p>Percepta’s article explores a different bottleneck: looking through a growing transformer history. Its system uses two-dimensional attention heads and geometric search. Here we test exact indexing inside a bounded fixed machine. A head-to-head result would require running both systems on the same workload and hardware. <a href="https://www.percepta.ai/blog/can-llms-be-computers">Read Percepta’s article ↗</a></p>
          </div>
        </section>

        <div className="nms-prose nms-next">
          <p>The fixed neural machine covers seven straight-line programs over a finite integer domain. The Sudoku evidence comes from a larger executor that supports branching and memory.</p>
          <p><Link to="/replay?lab=model-decomposition">Take apart an actual layer output ↗</Link> <Link to="/replay">Explore the replay notebooks ↗</Link></p>
        </div>
      </article>
    </div>
  </main></MotionConfig>;
}
