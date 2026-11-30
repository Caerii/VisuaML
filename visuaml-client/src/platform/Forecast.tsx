import { useEffect, useState } from 'react';
import { forecastEvidence, forecastRecipe } from './scenes';

interface World {
  width: number;
  height: number;
  gate: number;
  target: [number, number];
  signal: number[];
  walls: number[];
}
interface Fixture { id: string; deadline: number; world: World }
interface Row {
  fixture: string;
  mode: string;
  events: number[];
  target_timeline: number[];
  followup_timeline: number[];
}
interface Archive { fixtures: Fixture[]; rows: Row[]; graph_sha256: string; operators: string[] }
const modes = {
  natural: 'Natural feedback', swap: 'Paired feedback',
  alternate_late: 'Later feedback', missing_coverage: 'Insufficient coverage',
};
const eventLabels = ['Outcome code', 'Wait arrival', 'Shown arrival', 'Encoded score', 'Learned choice', 'Candidate horizon', 'Dispatched action', 'Dispatch horizon', 'Open arrival'];

let archiveRequest: Promise<Archive> | undefined;

function loadArchive() {
  archiveRequest ??= fetch(forecastEvidence.record).then((response) => {
    if (!response.ok) throw new Error('The replay archive could not be loaded.');
    return response.json() as Promise<Archive>;
  }).catch((error: unknown) => {
    archiveRequest = undefined;
    throw error;
  });
  return archiveRequest;
}

function WorldGrid({ fixture }: { fixture: Fixture }) {
  const { width, height, walls, target, gate, signal } = fixture.world;
  return (
    <div className="vm-grid" role="img" aria-label={`Initial ${width} by ${height} world. Amber is the gate, violet is the target, and green is the starting signal.`}
      style={{ gridTemplateColumns: `repeat(${width}, 1fr)` }}>
      {walls.map((wall, index) => {
        const tile = index === gate ? 'gate' : index === target[1] * width + target[0] ? 'target' : signal[index] ? 'signal' : wall ? 'wall' : 'free';
        return <span key={index} data-tile={tile} />;
      })}
    </div>
  );
}

function Timeline({ label, values }: { label: string; values: number[] }) {
  const [tick, setTick] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing || tick >= values.length - 1) return;
    const timer = window.setTimeout(() => setTick(tick + 1), 450);
    return () => window.clearTimeout(timer);
  }, [playing, tick, values.length]);

  const active = playing && tick < values.length - 1;
  function togglePlayback() {
    if (active) {
      setPlaying(false);
      return;
    }
    if (tick === values.length - 1) setTick(0);
    setPlaying(true);
  }

  return (
    <div className="vm-timeline">
      <strong>{label}</strong>
      {values.length ? <>
        <ol aria-label={label}>{values.map((value, index) => (
          <li key={index} data-reached={Boolean(value)} aria-current={tick === index ? 'step' : undefined}
            aria-label={`Tick ${index + 1}, ${value ? 'reached' : 'pending'}`}>{index + 1}</li>
        ))}</ol>
        <div className="vm-tick-controls">
          <button type="button" aria-label={`${active ? 'Pause' : 'Play'} ${label}`} disabled={values.length < 2} onClick={togglePlayback}>{active ? 'Pause' : 'Play'}</button>
          <input type="range" aria-label={`Inspect ${label} tick`} min={1} max={values.length} value={tick + 1}
            onChange={(event) => { setPlaying(false); setTick(Number(event.target.value) - 1); }} />
          <output>{values[tick] ? 'Reached' : 'Pending'}</output>
        </div>
      </> : <span> No frames recorded</span>}
    </div>
  );
}

export function Forecast() {
  const [archive, setArchive] = useState<Archive>();
  const [error, setError] = useState('');
  const [pair, setPair] = useState(0);
  const [gate, setGate] = useState('closed');
  const [mode, setMode] = useState<keyof typeof modes>('natural');

  useEffect(() => {
    let current = true;
    loadArchive().then((record) => { if (current) setArchive(record); })
      .catch(() => { if (current) setError('The replay archive could not be loaded.'); });
    return () => { current = false; };
  }, []);

  if (error) return <p role="alert">{error}</p>;
  if (!archive) return <p role="status">Loading the recorded v104 experiment…</p>;
  const pairs = archive.fixtures.filter((fixture) => fixture.id.endsWith('-closed'));
  const stem = pairs[pair].id.slice(0, -7);
  const id = `${stem}-${gate}`;
  const fixture = archive.fixtures.find((entry) => entry.id === id);
  const row = archive.rows.find((entry) => entry.fixture === id && entry.mode === mode);
  if (!fixture || !row) return <p role="alert">The selected condition is missing from the archive.</p>;
  const [outcome, actual, shown, , , , , horizon] = row.events;
  return (
    <section className="vm-card">
      <div className="vm-controls">
        <label>Matched pair <select value={pair} onChange={(event) => setPair(Number(event.target.value))}>
          {pairs.map((entry, index) => <option key={entry.id} value={index}>{index + 1}</option>)}
        </select></label>
        <label>Initial gate <select value={gate} onChange={(event) => setGate(event.target.value)}>
          <option value="closed">Closed</option><option value="open">Open</option>
        </select></label>
        <label>Condition <select value={mode} onChange={(event) => setMode(event.target.value as keyof typeof modes)}>
          {Object.entries(modes).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select></label>
      </div>
      <div className="vm-two">
        <figure><WorldGrid fixture={fixture} /><figcaption>Initial world · amber gate · violet target · green signal</figcaption></figure>
        <div>
          <dl className="vm-metrics">
            <div><dt>Deadline</dt><dd>{fixture.deadline}</dd></div>
            <div><dt>Wait arrival</dt><dd>{actual < 0 ? '—' : actual === 0 ? 'No arrival' : actual}</dd></div>
            <div><dt>Shown arrival</dt><dd>{shown < 0 ? '—' : shown === 0 ? 'No arrival' : shown}</dd></div>
            <div><dt>Decision</dt><dd aria-live="polite">{outcome === 1 ? 'Rejected coverage' : outcome === 2 ? 'Rejected request' : horizon < 0 ? 'Stop' : `Open · ${horizon} ticks`}</dd></div>
          </dl>
          <Timeline key={`${id}/${mode}/wait`} label="Wait target timeline" values={row.target_timeline} />
          <Timeline key={`${id}/${mode}/open`} label="Open target timeline" values={row.followup_timeline} />
        </div>
      </div>
      <details><summary>Events and provenance</summary>
        <dl className="vm-metrics">{eventLabels.map((label, index) => (
          <div key={label}><dt>{label}</dt><dd>{row.events[index] < 0 ? '—' : row.events[index]}</dd></div>
        ))}</dl>
        <p>{archive.fixtures.length} worlds · {archive.rows.length} recorded conditions · {archive.operators.length} operator kinds</p>
        <p className="vm-hash">TorchScript SHA-256 <code>{archive.graph_sha256}</code></p>
        <p><a href={forecastEvidence.ir}>Graph IR</a> · <a href={forecastEvidence.graph} download="graph.pt">Frozen graph</a> · <a href={forecastEvidence.record}>Replay archive</a></p>
        <pre>{forecastRecipe}</pre>
      </details>
    </section>
  );
}
