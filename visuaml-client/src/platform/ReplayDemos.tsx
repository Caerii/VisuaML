import { useEffect, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { Link } from 'react-router-dom';
import neural from './neuralMachineEvidence.json';
import affine from './affine-demo.json';
import { useTimeline } from './useTimeline';

const programNames: Record<string, string> = {
  identity: 'Return the input',
  affine: 'Add a constant',
  quadratic: 'Square and subtract 3',
  locals_tee: 'Store and reuse a value',
  eqz: 'Test whether the input is zero',
  less_than: 'Check a lower threshold',
  greater_than_drop: 'Check an upper threshold',
};

const instructionNames: Record<string, string> = {
  'local.get': 'Copy a stored value onto the stack',
  'local.set': 'Move the top value into a local slot',
  'local.tee': 'Save the top value and leave it on the stack',
  'i32.const': 'Put a constant on the stack',
  'i32.add': 'Add the last two values',
  'i32.sub': 'Subtract the top value from the one below',
  'i32.mul': 'Multiply the last two values',
  'i32.eqz': 'Replace the top value with 1 if zero, or 0 otherwise',
  'i32.lt_s': 'Check whether the lower value is less than the top value',
  'i32.gt_s': 'Check whether the lower value is greater than the top value',
  drop: 'Discard the top value',
  end: 'Return the result',
};

export function NeuralMachineReplay() {
  const [programIndex, setProgramIndex] = useState(2);
  const [input, setInput] = useState(-1);
  const [native, setNative] = useState<number>();
  const [error, setError] = useState('');
  const program = neural.programs[programIndex];
  const trace = program.traces.find((item) => item.input === input) ?? program.traces[0];
  const { index, playing, seek, toggle } = useTimeline(trace.steps.length, 720);
  const reduced = useReducedMotion();
  const step = trace.steps[index];
  const finalStack = trace.steps[trace.steps.length - 1].stack;
  const expected = finalStack[finalStack.length - 1];

  useEffect(() => {
    let cancelled = false;
    const bytes = Uint8Array.from(program.wasm.match(/../g) ?? [], (value) => Number.parseInt(value, 16));
    WebAssembly.instantiate(bytes).then(({ instance }) => {
      const run = instance.exports.run as (argument: number) => number;
      if (!cancelled) setNative(run(input));
    }).catch(() => { if (!cancelled) setError('The original WASM program could not run.'); });
    return () => { cancelled = true; };
  }, [input, program]);

  function change(next: number, value: number) {
    if (next === programIndex && value === input) return;
    setNative(undefined);
    setError('');
    seek(0);
    setProgramIndex(next);
    setInput(value);
  }

  return <>
    <header className="rn-lesson-intro">
      <h2>What if the program were an input to a neural network?</h2>
      <p>Change the program while keeping the neural machine’s weights fixed. Step through the network’s saved stack, then compare its result with the original program running live in WebAssembly.</p>
    </header>
    <div className="rn-tools rn-demo-controls">
      <label>Program <select aria-label="Program" value={programIndex} onChange={(event) => change(Number(event.target.value), input)}>
        {neural.programs.map((item, position) => <option key={item.id} value={position}>{programNames[item.id]}</option>)}
      </select></label>
      <label>Input <select aria-label="Input" value={input} onChange={(event) => change(programIndex, Number(event.target.value))}>
        {program.traces.map((item) => <option key={item.input}>{item.input}</option>)}
      </select></label>
      <button type="button" onClick={toggle}>{playing ? 'Pause' : 'Play instructions'}</button>
    </div>
    <figure className="rn-figure" data-figure="neural-machine">
      <figcaption>Stack after each instruction</figcaption>
      <div className="rn-machine-steps">
        {trace.steps.map((item, i) => <button type="button" key={i} aria-current={i === index ? 'step' : undefined} onClick={() => seek(i)}>
          {item.operation}{item.argument === null ? '' : ` ${item.argument}`}
        </button>)}
      </div>
      <p>{instructionNames[step.operation]}.</p>
      <motion.div key={`${programIndex}/${input}/${index}`} className="rn-stack"
        initial={reduced ? false : { opacity: .62 }} animate={{ opacity: 1 }} transition={{ duration: reduced ? 0 : .16 }}
        aria-label="Stack values, top at the right">
        {step.stack.length ? step.stack.map((value, i) => <code key={i}>{value}</code>) : <span>Empty stack</span>}
      </motion.div>
      <p className="rn-figure-axis">The rightmost value is at the top of the stack. Local values: {step.locals.join(', ')}</p>
    </figure>
    {error && <p role="alert">{error}</p>}
    <div className="rn-explain" role="status">
      <p>Saved neural result <strong>{expected}</strong> · Live WASM result <strong>{native ?? 'Checking…'}</strong>{native === undefined ? '' : native === expected ? ' · Match' : ' · Different'}</p>
      <p>One set of weights was checked across {neural.checkedInputs.toLocaleString()} program/input pairs. The stack shows saved neural states. The WASM comparison runs in your browser.</p>
    </div>
    <details className="rn-original"><summary>Evidence and scope</summary>
      <p>These are bounded straight-line programs. The constructed network routes instructions with fixed matrices and uses gated arithmetic.</p>
      <p>Fixed weights SHA-256 <code>{neural.weights}</code></p>
    </details>
  </>;
}

const fixture = affine.cases[0].nominal;
const { weight, bias } = affine.handoff.source;
const format = (value: number) => value.toLocaleString('en-US', { maximumFractionDigits: 5, useGrouping: false });

export function ModelDecompositionReplay() {
  const [output, setOutput] = useState(0);
  const [ablate, setAblate] = useState(false);
  const reduced = useReducedMotion();
  const inputs = fixture.input.map((value, index) => ablate && index === 0 ? 0 : value);
  const terms = weight[output].map((value, index) => value * inputs[index]).concat(bias[output]);
  const total = terms.reduce((sum, value) => sum + value, 0);
  const limit = Math.max(...weight.flatMap((row) => row.map((value, index) => Math.abs(value * fixture.input[index]))), ...bias.map(Math.abs));
  return <>
    <header className="rn-lesson-intro">
      <h2>Which input pushed this layer’s output up?</h2>
      <p>A layer can return a number without telling you where it came from. Break an output into its weighted inputs and starting offset. Then remove the first input to see exactly which contribution disappears.</p>
    </header>
    <div className="rn-tools rn-demo-controls">
      <label>Output <select aria-label="Output" value={output} onChange={(event) => setOutput(Number(event.target.value))}>
        {weight.map((_, index) => <option value={index} key={index}>Output {index + 1}</option>)}
      </select></label>
      <button type="button" className="rn-primary" aria-pressed={ablate} onClick={() => setAblate((value) => !value)}>
        {ablate ? 'Restore input 1' : 'Set input 1 to zero'}
      </button>
    </div>
    <figure className="rn-figure" data-figure="decomposition">
      <figcaption>Contributions to output {output + 1}</figcaption>
      <div className="rn-contributions">
        {terms.map((value, index) => <div className="rn-contribution" key={index}>
          <span>{index === inputs.length ? 'Starting offset' : `Input ${index + 1}`}</span>
          <div className="rn-contribution-axis">
            <motion.div initial={false} animate={{ width: `${Math.abs(value) / limit * 50}%` }}
              transition={{ duration: reduced ? 0 : .26 }}
              data-negative={value < 0} />
          </div>
          <strong>{format(value)}</strong>
        </div>)}
      </div>
      <p className="rn-figure-axis">Left subtracts · right adds · zero is the center line</p>
    </figure>
    <div className="rn-explain" role="status">
      <p>Output <strong>{format(total)}</strong> · Recorded PyTorch output <strong>{format(fixture.reference[output])}</strong></p>
      <p>{ablate ? `Removing input 1 changed this output by ${format(total - fixture.reference[output])}. The other contributions stayed fixed.` : 'Set input 1 to zero to see how much this output depends on that input.'}</p>
    </div>
    <p><Link to="/computations/affine">Compare full layer executions ↗</Link> · <Link to="/architectures">Inspect a decoder’s architecture ↗</Link></p>
  </>;
}
