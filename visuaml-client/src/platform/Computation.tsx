import { useState } from 'react';
import { Link } from 'react-router-dom';
import { z } from 'zod';
import { useTimeline } from './useTimeline';
import raw from './affine-demo.json';

const sourceUrl = new URL('./affine-demo.json', import.meta.url).href;
const stages = [
  { id: 'pad', title: 'Prepare inputs', explanation: 'Embed the source vector into the optical interface.' },
  { id: 'rotate-input', title: 'Input unitary', explanation: 'Rotate the input into the singular-vector basis.' },
  { id: 'scale', title: 'Apply gain', explanation: 'Scale each mode by its singular value and the selected gain factor.' },
  { id: 'rotate-output', title: 'Output unitary', explanation: 'Recombine the scaled components into the output basis.' },
  { id: 'crop', title: 'Select outputs', explanation: 'Keep the source layer’s output modes.' },
  { id: 'bias', title: 'Add bias', explanation: 'Add the original bias in the electronic stage.' },
] as const;

const vector = z.array(z.number().finite()).min(1).max(64);
const runSchema = z.object({
  input: vector, reference: vector, output: vector, gain_error: z.number().finite(),
  observed_l2_error: z.number().finite().nonnegative(), gain_l2_bound: z.number().finite().nonnegative(),
  events: z.array(z.object({ kind: z.string(), values: vector })).length(stages.length)
    .refine((values) => values.every((value, i) => value.kind === stages[i].id), 'Unexpected stage order'),
});
const digest = z.string().regex(/^[a-f0-9]{64}$/);
const sceneSchema = z.object({
  schema: z.literal('visuaml.affine-scene.v1'),
  graph: z.object({
    schema: z.literal('visuaml.semantic-affine-graph.v1'), computation_id: digest,
    operations: z.array(z.object({ id: digest, name: z.string(), kind: z.literal('affine'), inputs: z.array(z.string()), output: z.string() })).length(1),
  }),
  handoff: z.object({
    schema: z.literal('visuaml.optical-affine.v2'), computation_id: digest, plan_id: digest,
    modes: z.number().int().min(1).max(64), scales: vector,
    source: z.object({
      operation: z.string().min(1), input_size: z.number().int().min(1).max(64),
      output_size: z.number().int().min(1).max(64), source_dtype: z.string(),
      weight: z.array(vector), bias: vector,
    }),
  }),
  receipt: z.object({
    kind: z.literal('numerical'), passed: z.boolean(), cases: z.number().int().positive(),
    max_l2_error: z.number().finite().nonnegative(), scope: z.string().min(1),
  }),
  cases: z.array(z.object({ label: z.string(), nominal: runSchema, perturbed: runSchema })).min(1),
}).superRefine(({ graph, handoff, cases, receipt }, context) => {
  const { source, modes, scales } = handoff;
  const fail = () => context.addIssue({ code: 'custom', message: 'Affine record shape or receipt mismatch' });
  if (graph.computation_id !== handoff.computation_id || graph.operations[0].name !== source.operation || modes !== Math.max(source.input_size, source.output_size) || scales.length !== modes ||
      source.weight.length !== source.output_size || source.bias.length !== source.output_size ||
      source.weight.some((row) => row.length !== source.input_size) || receipt.cases !== source.input_size + 1) fail();
  for (const { nominal, perturbed } of cases) {
    for (const run of [nominal, perturbed]) {
      if (run.input.length !== source.input_size || run.output.length !== source.output_size ||
          run.reference.length !== source.output_size ||
          run.events.some((event, i) => event.values.length !== (i < 4 ? modes : source.output_size))) fail();
    }
  }
});

const parsed = sceneSchema.safeParse(raw);
type Scene = z.infer<typeof sceneSchema>;
const numbers = (values: number[]) => values.map((value) => value.toFixed(4)).join(' · ');

function Values({ label, values, extent }: { label: string; values: number[]; extent: number }) {
  return <div className="vm-affine-values">
    <h3>{label}</h3>
    <div className="vm-affine-axis" aria-hidden="true"><span>{(-extent).toFixed(2)}</span><span>0</span><span>{extent.toFixed(2)}</span></div>
    <ol>{values.map((value, index) => <li key={index}>
      <span>Mode {index + 1}</span>
      <span className="vm-affine-bar" aria-hidden="true">
        <span data-negative={value < 0} style={{ width: `${50 * Math.abs(value) / extent}%` }} />
      </span>
      <output>{value.toFixed(4)}</output>
    </li>)}</ol>
  </div>;
}

function AffineEvidence({ scene }: { scene: Scene }) {
  return <aside className="vm-card vm-affine-evidence" aria-label="Evidence">
    <h2>Evidence</h2>
    <dl>
      <div><dt>Numerical comparison</dt><dd><strong>{scene.receipt.passed ? 'Basis check passed' : 'Basis check failed'}</strong>
        <p>{scene.receipt.cases} cases · max L2 error {scene.receipt.max_l2_error.toExponential(2)}</p></dd></div>
      <div><dt>Structural verification</dt><dd>Related λλ++ results prove denotation preservation for accepted typed edits. This SVD plan has a numerical receipt.</dd></div>
      <div><dt>Physical device accuracy</dt><dd>Unmeasured. Gain changes use a nominal simulation.</dd></div>
    </dl>
    <details><summary>Source and artifact identities</summary>
      <p className="vm-hash">Computation <code>{scene.handoff.computation_id}</code></p>
      <p className="vm-hash">Graph operation <code>{scene.graph.operations[0].id}</code></p>
      <p className="vm-hash">Optical plan <code>{scene.handoff.plan_id}</code></p>
      <a href={sourceUrl} download="affine-demo.json">Download computation record</a>
    </details>
  </aside>;
}

function AffineTimeline({ run }: { run: Scene['cases'][number]['nominal'] }) {
  const time = useTimeline(stages.length, 950);
  const stage = stages[time.index];
  const extent = Math.max(0.001, ...run.events.flatMap((event) => event.values.map(Math.abs)));
  return <section className="vm-card vm-affine-timeline">
    <h2>From layer to optical stages</h2>
    <ol className="vm-affine-steps" aria-label="Optical stages">{stages.map((entry, i) => <li key={entry.id}>
      <button type="button" aria-current={i === time.index ? 'step' : undefined} onClick={() => time.seek(i)}>{entry.title}</button>
    </li>)}</ol>
    <p>{stage.explanation}</p>
    <Values label={stage.title + ' amplitudes'} values={run.events[time.index].values} extent={extent} />
    <div className="vm-controls">
      <button type="button" onClick={time.toggle}>{time.playing ? 'Pause stages' : 'Play stages'}</button>
      <button type="button" disabled={time.index === 0} onClick={() => time.seek(time.index - 1)}>Previous stage</button>
      <button type="button" disabled={time.index === stages.length - 1} onClick={() => time.seek(time.index + 1)}>Next stage</button>
      <button type="button" onClick={time.reset}>Reset stages</button>
    </div>
    <label className="vm-affine-scrub">Stage {time.index + 1} of {stages.length}
      <input aria-label="Scrub optical stages" type="range" min={0} max={stages.length - 1}
        value={time.index} onChange={(event) => time.seek(Number(event.target.value))} />
    </label>
  </section>;
}

export function AffineScene() {
  const [selected, setSelected] = useState(0);
  const [gain, setGain] = useState('nominal');
  if (!parsed.success) return <p role="alert">The affine computation record is invalid.</p>;
  const scene = parsed.data;
  const { source, modes } = scene.handoff;
  const selectedCase = scene.cases[selected];
  const run = gain === 'nominal' ? selectedCase.nominal : selectedCase.perturbed;
  return <>
    <div className="vm-controls">
      <label>Input case <select value={selected} onChange={(event) => setSelected(Number(event.target.value))}>
        {scene.cases.map((item, index) => <option key={item.label} value={index}>{item.label}</option>)}
      </select></label>
      <label>Gain model <select value={gain} onChange={(event) => setGain(event.target.value)}>
        <option value="nominal">Nominal</option>
        <option value="perturbed">+5% common gain error</option>
      </select></label>
    </div>
    <div className="vm-affine-layout">
      <div className="vm-affine-primary">
        <section className="vm-card vm-affine-source">
          <h2>PyTorch projection</h2>
          <p>{source.input_size} inputs → {source.output_size} outputs · {source.source_dtype} · {modes} optical modes</p>
          <details><summary>Inspect weight, bias and input</summary>
            <table aria-label="Projection weights"><caption>Weight matrix W</caption>
              <tbody>{source.weight.map((row, i) => <tr key={i}>{row.map((entry, j) => <td key={j}>{entry}</td>)}</tr>)}</tbody>
            </table>
            <p>Bias {numbers(source.bias)}<br />Input {numbers(run.input)}<br />Singular values {numbers(scene.handoff.scales)}</p>
          </details>
        </section>
        <AffineTimeline key={`${selected}/${gain}`} run={run} />
        <section className="vm-card">
          <h2>Compare executions</h2>
          <dl className="vm-metrics">
            <div><dt>Torch reference</dt><dd>{numbers(run.reference)}</dd></div>
            <div><dt>Optical simulation</dt><dd>{numbers(run.output)}</dd></div>
            <div><dt>Observed L2 error</dt><dd>{run.observed_l2_error.toExponential(3)}</dd></div>
            <div><dt>Gain-only L2 bound</dt><dd>{run.gain_l2_bound.toExponential(3)}</dd></div>
          </dl>
          <p>Bound = |gain error| × largest singular value × input L2 norm, excluding floating-point rounding.</p>
        </section>
      </div>
      <AffineEvidence scene={scene} />
    </div>
  </>;
}

export function ComputationPage() {
  return <main className="vm-main">
    <h1>One layer, two executions</h1>
    <p className="vm-lede">Follow a rectangular PyTorch projection through an optical factorization and compare every simulated stage with its original output.</p>
    <AffineScene />
    <div className="vm-actions"><Link to="/library">Reproduce in Python →</Link><Link to="/present?playlist=photonics&amp;scene=affine">Open the photonics presentation →</Link></div>
  </main>;
}
