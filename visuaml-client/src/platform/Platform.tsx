import { useEffect, useId, useState, type ReactNode } from 'react';
import { Link, NavLink, useParams, useSearchParams } from 'react-router-dom';
import { AffineScene } from './Computation';
import { CompilerTrace } from './CompilerTrace';
import { Forecast } from './Forecast';
import { playlists, scenes, speakerNotes, type SceneDefinition } from './scenes';
import capabilityRegistry from '../../backend/visuaml/capabilities.v1.json';
import './platform.css';

const nav = [['Tour', '/tour'], ['Studio', '/studio'], ['Architectures', '/architectures'], ['Compiler', '/compiler'], ['Replay', '/replay'], ['Photonics', '/photonics'], ['Research', '/research'], ['Present', '/present']];
const labs = [
  ['replay-viewer.html', 'Replay viewer'], ['index.html', 'Voxel terrain'],
  ['pocket.html', 'Pocket cartridge'], ['pocket-tape.html', 'Pocket Tape'],
  ['pocket-tape-fork.html', 'Pocket Tape fork'], ['pocket-universal.html', 'Universal execution'],
  ['pocket-cellular.html', 'Cellular automata'], ['pocket-coupled.html', 'Coupled controllers'],
  ['pocket-world-inference.html', 'World inference'], ['pocket-world-statistics.html', 'World statistics'],
  ['pocket-goal-planning.html', 'Goal planning'], ['pocket-paired-goals.html', 'Paired goals'],
  ['dependency-fusion.html', 'Dependency fusion'], ['voxel-call-checkpoint.html', 'Checkpoint continuation'],
];

export function PlatformFrame({ children }: { children: ReactNode }) {
  return <div className="vm-shell">
    <header className="vm-header">
      <Link to="/" className="vm-brand"><span aria-hidden="true">◈</span> VisuaML</Link>
      <nav aria-label="VisuaML workspaces">{nav.map(([title, path]) => <NavLink key={path} to={path}>{title}</NavLink>)}</nav>
    </header>
    {children}
  </div>;
}

export function PlatformHome() {
  return <main className="vm-main">
    <section className="vm-hero">
      <div><p className="vm-kicker">Open research environment</p>
        <h1>Make neural computation inspectable.</h1>
        <p className="vm-lede">Follow a computation from graph to execution. Change its inputs, inspect what the compiler preserves, and replay the evidence behind a learned decision.</p>
        <div className="vm-actions"><Link className="vm-button" to="/tour">Start the tour</Link><Link className="vm-button vm-secondary" to="/replay">Explore an experiment</Link><Link to="/library">Build with the library →</Link></div>
      </div>
      <div className="vm-card vm-pipeline" aria-label="A workflow from representation to evidence">
        {['Represent', 'Transform', 'Verify', 'Replay'].map((step, index) => (
          <div key={step}><span aria-hidden="true">{['◇', '⇄', '✓', '↺'][index]}</span>{step}</div>
        ))}
      </div>
    </section>
    <section><h2>Research workspaces</h2>
      <div className="vm-cards">{[
        ['One layer, two executions', '/computations/affine', 'Compare a PyTorch projection with optical simulation.'],
        ['Studio', '/studio', 'Build and inspect model graphs.'],
        ['Architecture atlas', '/architectures', 'Explore the operators inside neural architectures.'],
        ['Compiler lab', '/compiler', 'Follow typed transformations and target lowering.'],
        ['Interpretability', '/interpretability', 'Intervene on the feedback a frozen controller sees.'],
        ['Photonic lab', '/photonics', 'Explore phase and interference in a two-port circuit.'],
        ['Example library', '/examples', 'Find a computation or experiment to explore.'],
      ].map(([title, path, description]) => <Link className="vm-card" key={path} to={path}><h3>{title} →</h3><p>{description}</p></Link>)}</div>
    </section>
  </main>;
}

function Parameter({ label, value, min, max, step = 1, onChange }: { label: string; value: number; min: number; max: number; step?: number; onChange: (value: number) => void }) {
  const id = useId();
  return <div className="vm-range">
    <label htmlFor={id}>{label}</label> <output htmlFor={id}>{value}</output>
    <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} />
  </div>;
}

function NumericScene({ kind }: { kind: 'neuron' | 'representation' | 'verify' | 'optical' }) {
  const [a, setA] = useState(1);
  const [b, setB] = useState(2);
  const [weight, setWeight] = useState(1.5);
  const [phase, setPhase] = useState(90);
  const [law, setLaw] = useState('valid');
  const [representation, setRepresentation] = useState('graph');
  const preactivation = weight * a - b + 0.5;
  const power = Math.cos(phase * Math.PI / 360) ** 2;
  const left = a * (b + 1);
  const right = a * b + (law === 'valid' ? a : 1);
  return <section className="vm-card">
    {kind === 'optical' ? <>
      <Parameter label="Relative phase (degrees)" value={phase} min={0} max={360} onChange={setPhase} />
      <div className="vm-ports">{[power, 1 - power].map((value, index) => <label key={index}>Port {index + 1}<meter min={0} max={1} value={value} /><output>{(100 * value).toFixed(1)}%</output></label>)}</div>
      <p>Equal-amplitude inputs recombine at a lossless splitter. The outputs follow cos²(φ/2) and sin²(φ/2).</p>
    </> : <>
      <div className="vm-controls">
        <Parameter label="Input A" value={a} min={-3} max={3} step={kind === 'verify' ? 1 : 0.1} onChange={setA} />
        <Parameter label="Input B" value={b} min={-3} max={3} step={kind === 'verify' ? 1 : 0.1} onChange={setB} />
        {kind === 'neuron' && <Parameter label="Weight A" value={weight} min={-3} max={3} step={0.1} onChange={setWeight} />}
      </div>
      {kind === 'neuron' && <><pre>z = {weight} × {a} − ({b}) + 0.5 = {preactivation.toFixed(2)}</pre><p>Activation <output className="vm-result">{Math.max(0, preactivation).toFixed(2)}</output></p></>}
      {kind === 'representation' && <>
        <label>Representation <select value={representation} onChange={(event) => setRepresentation(event.target.value)}><option value="graph">Graph</option><option value="matrix">Matrix</option><option value="program">Program</option></select></label>
        <pre>{representation === 'graph' ? 'A ── ×2 ──┐       A ── ×(−1) ──┐\n          + → y₁               + → y₂\nB ─── ×1 ──┘       B ─── ×3 ──┘' : representation === 'matrix' ? '⎡ 2  1 ⎤ ⎡A⎤\n⎣−1  3 ⎦ ⎣B⎦' : 'y1 = 2 * a + b\ny2 = -a + 3 * b'}</pre>
        <p>Output <output className="vm-result">[{(2 * a + b).toFixed(2)}, {(-a + 3 * b).toFixed(2)}]</output></p>
      </>}
      {kind === 'verify' && <>
        <label>Candidate rewrite <select value={law} onChange={(event) => setLaw(event.target.value)}><option value="valid">A × B + A</option><option value="mutant">A × B + 1</option></select></label>
        <pre>{`Original A × (B + 1) = ${left}\nCandidate = ${right}`}</pre>
        <p><output className="vm-result">{left === right ? 'Agrees on this input' : 'Counterexample found'}</output></p>
      </>}
    </>}
  </section>;
}

function Scene({ scene }: { scene: SceneDefinition }) {
  if (scene.kind === 'affine') return <AffineScene />;
  if (scene.kind === 'compiler') return <><CompilerTrace /><p><Link to='/compiler'>Open the live compiler lab →</Link></p></>;
  if (scene.kind === 'forecast') return <Forecast />;
  if (scene.kind === 'workspace') return <div className="vm-card"><Link className="vm-button" to={scene.path ?? '/examples'}>Open {scene.title.toLowerCase()} workspace</Link></div>;
  return <NumericScene kind={scene.kind} />;
}

type Playlist = keyof typeof playlists;

export function Tour({ present = false, fixed }: { present?: boolean; fixed?: string }) {
  const { chapter } = useParams();
  const [query, setQuery] = useSearchParams();
  const [reset, setReset] = useState(0);
  const [full, setFull] = useState(false);
  const list = query.get('playlist');
  const playlist: Playlist = list && Object.prototype.hasOwnProperty.call(playlists, list) ? list as Playlist : 'general';
  const entries = present ? playlists[playlist].map((id) => scenes.find((entry) => entry.id === id)!) : scenes;
  const index = Math.max(0, entries.findIndex((entry) => entry.id === (fixed ?? chapter ?? query.get('scene'))));
  const scene = entries[index];
  const chapterLink = (id: string) => present ? `/present?playlist=${playlist}&scene=${id}` : `/tour/${id}`;

  useEffect(() => {
    if (!present) return;
    function move(event: KeyboardEvent) {
      if (event.key === 'Escape' && full) setFull(false);
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey ||
          (event.target instanceof Element && event.target.closest('input,select,button,a,textarea,summary,[contenteditable]'))) return;
      const offset = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
      const next = entries[index + offset];
      if (offset && next) {
        event.preventDefault();
        setQuery({ playlist, scene: next.id });
      }
    }
    window.addEventListener('keydown', move);
    return () => window.removeEventListener('keydown', move);
  }, [entries, full, index, playlist, present, setQuery]);

  return <main className={`vm-main ${full ? 'vm-full' : ''}`}>
    {present && <div className="vm-controls vm-present">
      <label>Playlist <select value={playlist} onChange={(event) => setQuery({ playlist: event.target.value })}>
        <option value="general">General</option><option value="photonics">Photonics</option><option value="research">Research</option>
      </select></label>
      <button type="button" onClick={() => setFull(!full)}>{full ? 'Exit full screen' : 'Full screen'}</button>
    </div>}
    <div className={fixed ? '' : 'vm-workspace'}>
      {!fixed && !full && <nav className="vm-chapters" aria-label="Chapters">
        <p className="vm-kicker">{present ? 'Presentation' : 'Guided tour'}</p>
        {entries.map((entry) => <Link key={entry.id} to={chapterLink(entry.id)} aria-current={entry.id === scene.id ? 'page' : undefined}>{entry.title}</Link>)}
      </nav>}
      <article className="vm-scene">
        <h1>{scene.title}</h1><p className="vm-lede">{scene.question}</p><p className="vm-scope">{scene.scope}</p>
        <Scene key={`${scene.id}/${reset}`} scene={scene} />
        <div className="vm-actions">
          {!fixed && index > 0 && <Link to={chapterLink(entries[index - 1].id)}>← Previous</Link>}
          {scene.kind !== 'workspace' && <button type="button" onClick={() => setReset(reset + 1)}>Reset scene</button>}
          {!fixed && index + 1 < entries.length && <Link to={chapterLink(entries[index + 1].id)}>Next →</Link>}
        </div>
        {present && <details><summary>Speaker notes</summary><p>{speakerNotes[scene.id]}</p></details>}
      </article>
    </div>
  </main>;
}

export function Examples() {
  return <main className="vm-main"><h1>Example library</h1>
    <h2>Executable recipes</h2>
    <div className="vm-cards">{capabilityRegistry.examples.map((example) => <section className="vm-card" key={example.id}>
      <h3>{example.title}</h3><p>{example.question}</p><small>{example.scope}</small>
      <details><summary>Python recipe</summary><pre>{example.recipe}</pre></details>
      {example.route && <p><Link to={example.route}>Open example →</Link></p>}
    </section>)}</div>
    <h2>Tour scenes</h2>
    <div className="vm-cards">
    {scenes.map((scene) => <Link className="vm-card" to={`/tour/${scene.id}`} key={scene.id}>
      <h2>{scene.title}</h2><p>{scene.question}</p><small>{scene.scope}</small>
    </Link>)}
  </div></main>;
}

export function Replay() {
  const [query, setQuery] = useSearchParams();
  const active = labs.find(([file]) => file === query.get('lab'));
  return <main className="vm-main">
    <h1>Replay</h1><p className="vm-lede">Inspect the original Pocket forecast handoff or open a simulation lab.</p>
    <div className="vm-controls"><label>Replay workspace <select value={active?.[0] ?? ''} onChange={(event) => setQuery(event.target.value ? { lab: event.target.value } : {})}>
      <option value="">Pocket forecast handoff</option>
      {labs.map(([file, title]) => <option key={file} value={file}>{title}</option>)}
    </select></label>{active && <a href={`/replay-lab/${active[0]}`} target="_blank" rel="noreferrer">Open independently ↗</a>}</div>
    {active ? <iframe key={active[0]} className="vm-iframe" title={active[1]} src={`/replay-lab/${active[0]}`} /> : <Forecast />}
  </main>;
}
export function Library() {
  return <main className="vm-main">
    <h1>Python library</h1>
    <p className="vm-lede">Use VisuaML Replay to capture a source-bound checkpoint, compare executions, and inspect their first divergence.</p>
    <div className="vm-cards">
      <section className="vm-card">
        <h2>Reproduce the affine computation</h2>
        <pre>python -m visuaml.computation --output projection.json</pre>
        <Link to="/computations/affine">Inspect the same layer in the browser →</Link>
      </section>
      <section className="vm-card">
        <h2>Install from the checkout</h2>
        <pre>{'python -m pip install -e .\nvisuaml-replay --help'}</pre>
        <Link to="/docs">Open VisuaML documentation →</Link>
      </section>
      <section className="vm-card">
        <h2>Replay an experiment</h2>
        <p>The Pocket forecast handoff bundles its frozen graph, inlined IR, and the records needed to compare paired results.</p>
        <Link to="/replay">Open Pocket forecast handoff →</Link>
      </section>
      <section className="vm-card">
        <h2>Explore the research evidence</h2>
        <p>Find compiler observations, numerical checks and source-linked research artifacts.</p>
        <Link to="/research/library">Open the research library →</Link>
      </section>
    </div>
  </main>;
}
