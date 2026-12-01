import { motion, useReducedMotion } from 'framer-motion';
import type { ReplayLesson } from './replayLessons';
import { ReplaySignalMap, type SignalMap } from './ReplaySignalMap';

export interface ReplayTrack {
  label: string;
  values: string[];
}

type FigureSpec = ReplayLesson['figure'];
const colors = ['#abcaff', '#ffc48f', '#91dec0', '#dcb6fa', '#f1b3ca', '#c9d0a4'];
const quiet = new Set(['Blocked', 'Quiet', 'Pending', 'Different']);
const reached = new Set(['Active', 'Reached', 'Cross', 'Same']);

function Sequence({ tracks, step, onStep, startAt }: { tracks: ReplayTrack[]; step: number; onStep: (step: number) => void; startAt: number }) {
  const length = Math.max(...tracks.map((track) => track.values.length));
  const signals = [...new Set(tracks.flatMap((track) => track.values))];
  const compact = signals.every((value) => quiet.has(value) || reached.has(value));
  const split = tracks.length > 1 ? Array.from({ length }, (_, index) =>
    tracks.every((track) => track.values[index] !== undefined) && new Set(tracks.map((track) => track.values[index])).size > 1
  ).indexOf(true) : -1;
  return <div className="rn-sequence" data-compact={compact}>
    {compact && <div className="rn-figure-legend">
      {signals.map((value) => <span key={value}><i data-tone={reached.has(value) ? 'reached' : 'quiet'} />{value}</span>)}
      {tracks.some((track) => track.values.length < length) && <span><i data-tone="missing" />No observation</span>}
    </div>}
    {tracks.map((track) => <div className="rn-sequence-lane" key={track.label}>
      <span className="rn-sequence-label">{track.label}</span>
      <div className="rn-sequence-cells" style={{ gridTemplateColumns: `repeat(${length}, minmax(${compact ? '.66rem' : '4.2rem'}, 1fr))` }}>
        {Array.from({ length }, (_, index) => {
          const value = track.values[index];
          const tone = value === undefined ? 'missing' : reached.has(value) ? 'reached' : quiet.has(value) ? 'quiet' : 'event';
          return <button type="button" key={index} data-tone={tone} data-value={value} data-current={index === step} data-split={index === split}
            aria-label={`${track.label}, step ${index + startAt}: ${value ?? 'not recorded'}`}
            aria-current={index === step ? 'step' : undefined}
            tabIndex={index === step ? 0 : -1}
            onClick={() => onStep(index)}>{compact ? <span>{index + startAt}</span> : (value ?? '—')}</button>;
        })}
      </div>
    </div>)}
    {compact && split >= 0 && <button className="rn-quiet rn-figure-jump" type="button" onClick={() => onStep(split)}>
      Jump to the first difference ({split + startAt})
    </button>}
  </div>;
}

function Lines({ tracks, step, ceiling }: { tracks: ReplayTrack[]; step: number; ceiling?: number }) {
  const reducedMotion = useReducedMotion();
  const series = tracks.map((track) => ({ label: track.label, values: track.values.map(Number) }));
  const values = series.flatMap((track) => track.values);
  const highest = Math.max(1, ceiling ?? 0, ...values);
  const lowest = Math.min(0, ...values);
  const length = Math.max(...tracks.map((track) => track.values.length));
  const x = (index: number) => 44 + index * 532 / Math.max(1, length - 1);
  const y = (value: number) => 144 - (value - lowest) * 124 / (highest - lowest);
  const ticks = [...new Set(Array.from({ length: 5 }, (_, index) => Math.round(lowest + index * (highest - lowest) / 4)))];
  const xTicks = [...new Set([0, Math.floor((length - 1) / 2), length - 1])];
  return <>
    <div className="rn-figure-legend">{series.map((track, index) => <span key={track.label}>
      <i style={{ backgroundColor: colors[index], opacity: index ? 1 : .75 }} />{track.label}
    </span>)}</div>
    <svg className="rn-lines" viewBox="0 0 608 178" aria-hidden="true">
      {ticks.map((tick) => <g key={tick}>
        <text x="32" y={y(tick) + 5} textAnchor="end">{tick}</text>
        <line x1="44" x2="576" y1={y(tick)} y2={y(tick)} className="rn-plot-rule" />
      </g>)}
      {xTicks.map((tick) => <text key={tick} x={x(tick)} y="168" textAnchor="middle">{tick + 1}</text>)}
      <motion.line x1={x(step)} x2={x(step)} y1="14" y2="144" initial={false}
        animate={{ x1: x(step), x2: x(step) }} transition={{ duration: reducedMotion ? 0 : .17 }} className="rn-plot-cursor" />
      {series.map((track, index) => {
        const points = track.values.map((value, offset) => `${x(offset)},${y(value)}`).join(' ');
        return <g key={track.label}>
          <polyline points={points} fill="none" stroke={colors[index]} strokeWidth="2.6" strokeDasharray={index ? '6 4' : undefined} />
          {track.values[step] !== undefined && <motion.circle cx={x(step)} cy={y(track.values[step])} r="5"
            fill={colors[index]} stroke="#101827" strokeWidth="1.5" initial={false}
            animate={{ cx: x(step), cy: y(track.values[step]) }} transition={{ duration: reducedMotion ? 0 : .17 }} />}
        </g>;
      })}
    </svg>
  </>;
}

function Bars({ tracks, ceiling }: { tracks: ReplayTrack[]; ceiling?: number }) {
  const reducedMotion = useReducedMotion();
  const maximum = Math.max(1, ceiling ?? 0, ...tracks.map((track) => Number(track.values[0])));
  return <div className="rn-bars">
    {tracks.map((track, index) => <div className="rn-bar" key={track.label}>
      <span>{track.label}</span><div className="rn-bar-rail">
        <motion.div style={{ backgroundColor: colors[index] }} initial={false}
          animate={{ width: `${Number(track.values[0]) * 100 / maximum}%` }}
          transition={{ duration: reducedMotion ? 0 : .32, ease: 'easeOut' }} />
      </div><strong>{track.values[0]}</strong>
    </div>)}
    <div className="rn-bar-scale"><span>0</span><span>{maximum}</span></div>
  </div>;
}

export function ReplayFigure({ spec, tracks, step, onStep, map }: {
  spec: FigureSpec;
  tracks: ReplayTrack[];
  step: number;
  onStep: (step: number) => void;
  map?: SignalMap;
}) {
  const selected = spec.series ? tracks.filter((track) => spec.series?.includes(track.label)) : tracks;
  if (!selected.some((track) => track.values.length)) return null;
  const numeric = selected.every((track) => track.values.length && track.values.every((value) => value.trim() && Number.isFinite(Number(value))));
  const kind = numeric ? spec.kind : 'sequence';
  return <figure className="rn-figure" data-figure={kind}>
    <figcaption>{spec.title}</figcaption>
    {map && <ReplaySignalMap map={map} step={step} />}
    {kind === 'line' && <Lines tracks={selected} step={step} ceiling={spec.ceiling} />}
    {kind === 'bars' && <Bars tracks={selected} ceiling={spec.ceiling} />}
    {kind === 'sequence' && <Sequence tracks={selected} step={step} onStep={onStep} startAt={spec.startAt ?? 1} />}
    {kind !== 'bars' && <p className="rn-figure-axis">{spec.xLabel ?? 'Step'}</p>}
  </figure>;
}
