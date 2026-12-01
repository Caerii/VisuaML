import { useCallback, useEffect, useRef, useState } from 'react';
import { MotionConfig, motion, useReducedMotion } from 'framer-motion';
import { Link } from 'react-router-dom';
import { IndexedMachine, machinePrograms, nativeMachine, programLabels, type MachineFrame, type MachineProgram } from './neuralMachine';
import type { MachineBenchmark } from './neuralMachineBenchmark.worker';
import { SudokuLiveTrace } from './SudokuLiveTrace';
import './neuralMachineStory.css';

function WordStack({ values, previous }: { values: number[]; previous: number[] }) {
  if (!values.length) return <span className="nms-empty">Empty</span>;
  return <>{values.map((value, i) => <span className="nms-word" data-changed={value !== previous[i]} key={i}>{value}</span>)}</>;
}

function describeInstruction(instruction: MachineProgram['instructions'][number], frame: MachineFrame, before: number[]) {
  const top = before.at(-1);
  const second = before.at(-2);
  const slot = instruction.local;
  switch (instruction.opcode) {
    case 'i32.const': return `Put the number ${frame.write} on the stack.`;
    case 'local.get': return `Copy ${frame.write} from slot ${slot} onto the stack. The saved value stays in its slot.`;
    case 'local.set': return `Move ${top} from the top of the stack into slot ${slot}.`;
    case 'local.tee': return `Save ${top} in slot ${slot} and keep it on the stack.`;
    case 'i32.add': return `Add ${second} and ${top}. Replace both numbers with ${frame.write}.`;
    case 'i32.sub': return `Subtract ${top} from ${second}. Replace both numbers with ${frame.write}.`;
    case 'i32.mul': return `Multiply ${second} by ${top}. Replace both numbers with ${frame.write}.`;
    case 'i32.eqz': return `Is ${top} zero? Replace it with ${frame.write}, which means ${frame.write === 1 ? 'yes' : 'no'}.`;
    case 'i32.lt_s': return `Is ${second} less than ${top}? Replace both with ${frame.write}, which means ${frame.write === 1 ? 'yes' : 'no'}.`;
    case 'i32.gt_s': return `Is ${second} greater than ${top}? Replace both with ${frame.write}, which means ${frame.write === 1 ? 'yes' : 'no'}.`;
    case 'drop': return `Remove ${top} from the top of the stack.`;
    case 'end': return `Finish the program and return ${top}.`;
  }
}

function MachineFigure() {
  const [programIndex, setProgram] = useState(2);
  const [input, setInput] = useState(3);
  const [native, setNative] = useState<{ key: string; value: number }>();
  const [error, setError] = useState('');
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState<{ frame: MachineFrame; previous?: MachineFrame; result?: number }>();
  const machineRef = useRef<IndexedMachine | null>(null);
  const reduced = useReducedMotion();
  const program = machinePrograms[programIndex];
  const frame = progress?.frame;
  const count = frame?.pc ?? 0;
  const total = program.instructions.length;
  const result = progress?.result;
  const previous = progress?.previous?.stack ?? [];
  const initialLocals = Array.from({ length: program.locals }, (_, slot) => slot === 0 ? input : 0);
  const previousLocals = progress?.previous?.locals ?? initialLocals;
  const operation = program.instructions[Math.max(0, count - 1)];
  const arithmetic = [[4, 'Add'], [5, 'Subtract'], [6, 'Multiply']] as const;
  const showCandidates = frame && arithmetic.some(([opcode]) => opcode === operation.index);
  const key = `${program.id}/${input}`;
  const nativeResult = result !== undefined && native?.key === key ? native.value : undefined;

  const executeThrough = useCallback((target: number) => {
    let machine = machineRef.current;
    let frame = progress?.frame;
    let previous = progress?.previous;
    if (!machine || target < machine.count) {
      machine = new IndexedMachine(program, input);
      machineRef.current = machine;
      frame = undefined;
      previous = undefined;
    }
    while (machine.count < target) {
      previous = frame;
      frame = machine.step(true);
    }
    if (frame) setProgress({ frame, previous, result: machine.done ? machine.result : undefined });
    if (machine.done) setPlaying(false);
  }, [input, program, progress]);

  function reset() {
    machineRef.current = null;
    setProgress(undefined);
    setPlaying(false);
    setError('');
  }

  function seek(target: number) {
    setPlaying(false);
    executeThrough(target);
  }

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => executeThrough(count + 1), 950);
    return () => window.clearTimeout(timer);
  }, [count, executeThrough, playing]);

  useEffect(() => {
    if (result === undefined) return;
    let currentRun = true;
    nativeMachine(program).then((wasm) => {
      if (currentRun) setNative({ key, value: wasm(input) });
    }).catch(() => {
      if (currentRun) setError('The browser could not run the independent WASM check.');
    });
    return () => { currentRun = false; };
  }, [input, key, program, result]);

  return <figure className="nms-figure nms-machine" aria-labelledby="nms-machine-title">
    <div className="nms-figure-header">
      <figcaption id="nms-machine-title">One machine, seven programs</figcaption>
    </div>
    <div className="nms-controls">
      <label>Program<select aria-label="Program" value={programIndex} onChange={(event) => {
        reset();
        setProgram(Number(event.target.value));
      }}>{machinePrograms.map((item, i) => <option value={i} key={item.id}>{programLabels[item.id]}</option>)}</select></label>
      <label>Input <span className="nms-range"><input type="range" aria-label="Machine input" min={-128} max={127} value={input} onChange={(event) => {
        reset();
        setInput(Number(event.target.value));
      }} /><output>{input}</output></span></label>
      <div className="nms-playback">
        <button type="button" className="nms-primary" onClick={() => {
          if (count === total) reset();
          setPlaying(!playing);
        }}>{playing ? 'Pause' : 'Play execution'}</button>
        <button type="button" onClick={() => seek(count + 1)} disabled={count >= total}>Next instruction</button>
        <button type="button" onClick={reset} disabled={count === 0 && !playing}>Reset</button>
      </div>
    </div>
    <div className="nms-machine-step" aria-live={playing ? 'off' : 'polite'}>
      <div className="nms-machine-count">
        <span>Instructions run</span>
        <strong data-instructions-run={count}>{count} <small>/ {total}</small></strong>
      </div>
      <div className="nms-machine-explanation">
        <h3>{frame ? 'Just ran' : 'Ready to run'} {frame && <code>{operation.opcode}{operation.argument === null ? '' : ` ${operation.argument}`}</code>}</h3>
        <p>{frame ? describeInstruction(operation, frame, previous) : 'Step through the code to see what each instruction reads, computes, or saves.'}</p>
      </div>
    </div>
    <div className="nms-circuit">
      <div className="nms-stage">
        <h3>Program</h3>
        <div className="nms-instructions">
          {program.instructions.map((instruction, i) => <button key={i} type="button" aria-current={count === i + 1 ? 'step' : undefined}
            aria-label={`Execute through instruction ${i + 1}: ${instruction.opcode}`} onClick={() => seek(i + 1)}>
            <span>{String(i + 1).padStart(2, '0')}</span>
            <code>{instruction.opcode}{instruction.argument === null ? '' : ` ${instruction.argument}`}</code>
          </button>)}
        </div>
      </div>
      <div className="nms-gates">
        <div className="nms-gate-core">
          <span>Network selects a result</span>
          {showCandidates ? <div className="nms-candidates" aria-label="Computed arithmetic candidates">
            {arithmetic.map(([opcode, label]) => <div key={opcode} data-selected={opcode === operation.index}>
              <span>{label}</span><code>{frame.candidates[opcode]}</code>
            </div>)}
          </div> : <code>{frame ? operation.opcode : 'Waiting for code'}</code>}
          {showCandidates && <small>Only the highlighted result goes on the stack.</small>}
        </div>
        <div className="nms-wire" aria-hidden="true">
        {showCandidates && !reduced && <motion.i key={`${key}/${count}`} initial={{ x: '0%', opacity: .2 }}
            animate={{ x: '95%', opacity: [0.2, 1, 0] }} transition={{ duration: .42, ease: 'easeOut' }}>
            <span>{frame.write}</span>
          </motion.i>}
        </div>
      </div>
      <div className="nms-stage nms-state" aria-live={playing ? 'off' : 'polite'}>
        <h3>What it remembers</h3>
        <p>Stack before <span className="nms-stack"><WordStack values={previous} previous={previous} /></span></p>
        <p>Stack after <span className="nms-stack"><WordStack values={frame?.stack ?? []} previous={previous} /></span></p>
        <div className="nms-memory-slots" aria-label="Saved values">
          {(frame?.locals ?? initialLocals).map((value, slot) => <p key={slot}>
            {slot === 0 ? 'Slot 0 (input)' : `Slot ${slot}`} <span className="nms-word" data-changed={value !== previousLocals[slot]}>{value}</span>
          </p>)}
        </div>
      </div>
    </div>
    <div className="nms-readout">
      <span>Program result <strong>{result ?? '…'}</strong></span>
      <span>Independent WASM <strong>{nativeResult ?? '…'}</strong></span>
      {nativeResult !== undefined && <span className="nms-match" data-match={nativeResult === result}>{nativeResult === result ? 'Outputs match' : 'Outputs disagree'}</span>}
      {error && <p role="alert">{error}</p>}
    </div>
    <p className="nms-count-note">The counter advances once per instruction the machine executes, including the final <code>end</code>.</p>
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
  ['program', 'Run two programs on one network'],
  ['sudoku', 'See how much work Sudoku takes'],
  ['routing', 'Compare two ways to look up a value'],
] as const;

export default function NeuralMachineStory() {
  return <MotionConfig reducedMotion="user"><main className="nms-page">
    <header className="nms-hero">
      <p className="nms-kicker">VisuaML Research</p>
      <h1>Could a language model run its own code?</h1>
      <p className="nms-deck">When a language model needs an exact answer, it can write Python code and send it to a tool to run. Could the model carry out each instruction itself and keep track of the results as it goes?</p>
      <p className="nms-deck">Percepta built a transformer, the type of network behind many language models, to run compiled programs. Here you can step through a smaller example of how a neural network follows instructions, then watch a separate Sudoku solver to see how much work a real program can take. <a href="https://www.percepta.ai/blog/can-llms-be-computers">Read Percepta’s research ↗</a></p>
      <div className="nms-hero-links">
        <a href="#program" className="nms-jump">Step through a program <span aria-hidden="true">↓</span></a>
        <a href="#sudoku">Watch the Sudoku solver</a>
      </div>
    </header>

    <div className="nms-body">
      <nav className="nms-toc" aria-label="Article sections">
        {chapters.map(([id, title]) => <a key={id} href={`#${id}`}>{title}</a>)}
      </nav>
      <article>
        <section id="program" aria-labelledby="nms-program-title">
          <div className="nms-prose">
            <h2 id="nms-program-title">Run two programs on one network</h2>
            <p>Think of the network as a tiny processor. The program tells it which operation to do next, and the network carries the result forward to the next instruction. Its settings, called weights, are fixed. To make it do something different, give it a different program.</p>
            <p>Click <strong>Next instruction</strong> to see how the first program calculates 3 × 3 − 3. The stack holds numbers the program is working on. The rightmost number is the top. Saved slots sit beside the stack so a program can keep a value for later.</p>
            <p>Keep the input at 3 and choose <em>Test for zero</em> from the Program menu. The first program returns 6. The second returns 0, which means false.</p>
          </div>
          <MachineFigure />
          <div className="nms-prose">
            <p>The stack is temporary storage. An instruction can place a value on it, combine the top two values, or remove one. A separate set of slots holds values that instructions can reuse. The figure shows both kinds of state after each instruction.</p>
            <p>The fixed machine computes several candidate results each step. The current instruction supplies a selector with one active entry, which lets one candidate through. A second selector directs the write to the right stack slot. The browser computes these transitions and checks the final answer against the original WASM bytes.</p>
          </div>
        </section>

        <section id="sudoku" aria-labelledby="nms-sudoku-title">
          <div className="nms-prose">
            <h2 id="nms-sudoku-title">See how much work Sudoku takes</h2>
            <p>A Sudoku solver has to remember the board, choose a digit, and decide what to do next. When a blank square runs out of digits that fit, the solver has to undo a guess and try again. On a hard puzzle, that search can take millions of instructions.</p>
            <p>Run the solver below and watch the board and instruction count update together. Your browser runs this solver directly as WebAssembly, a format for compiled programs. This separate demo shows the kind of workload an executor inside a model would need to handle.</p>
          </div>
          <SudokuLiveTrace />
          <div className="nms-prose">
            <p>Try Classic and then AI Escargot. Both boards use the same solver. Compare how many instructions and undone guesses each puzzle takes. <Link to="/replay?lab=sudoku">Open the original WASM demo ↗</Link></p>
          </div>
        </section>

        <section id="routing" aria-labelledby="nms-routing-title">
          <div className="nms-prose">
            <h2 id="nms-routing-title">Compare two ways to look up a value</h2>
            <p>Imagine selecting line 5 by multiplying every line by zero except line 5, which you multiply by one. Reading line 5 directly gives exactly the same value. In this machine, the program counter, stack position, and instruction selectors all have this structure.</p>
            <p>We implemented both paths. The dense path performs the matrix operations. The indexed path reads only the selected entries and writes only the selected slots. Use the benchmark to see what that change buys on your machine.</p>
          </div>
          <BenchmarkFigure />
          <div className="nms-prose">
            <p>These timings compare two ways to look up values in our small machine. Percepta measured a different operation in its transformer, which looks up information from earlier steps as the program runs.</p>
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
