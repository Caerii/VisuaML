import { useEffect, useRef } from 'react';

export interface SignalMap {
  width: number;
  height: number;
  gate: number;
  watch: number;
  walls: string;
  opened: string[];
  closed: string[];
}

function MapPanel({ map, frames, open, step }: { map: SignalMap; frames: string[]; open: boolean; step: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const name = open ? 'Gate opened' : 'Gate stays closed';
  const frame = frames[step];

  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context || !frame) return;
    const tile = 16;
    for (let cell = 0; cell < frame.length; cell++) {
      const x = (cell % map.width) * tile;
      const y = Math.floor(cell / map.width) * tile;
      const wall = map.walls[cell] === '1' && !(cell === map.gate && open && step > 0);
      context.fillStyle = wall ? '#43536b' : frame[cell] === '1' ? '#73d8b0' : '#14243a';
      context.fillRect(x, y, tile, tile);
      context.strokeStyle = '#0b1422';
      context.lineWidth = 1;
      context.strokeRect(x + .5, y + .5, tile - 1, tile - 1);
      if (cell === map.gate || cell === map.watch) {
        if (cell === map.gate) {
          context.strokeStyle = '#ffc48f';
          context.lineWidth = 2;
          context.strokeRect(x + 1, y + 1, tile - 2, tile - 2);
        }
        if (cell === map.watch) {
          context.strokeStyle = '#f1f5ff';
          context.lineWidth = 2;
          context.strokeRect(x + 4, y + 4, tile - 8, tile - 8);
        }
      }
    }
  }, [frame, map, open, step]);

  return <div className="rn-map-panel">
    <strong>{name}</strong>
    <canvas ref={canvas} width={map.width * 16} height={map.height * 16} role="img"
      aria-label={`${name}, world step ${step}. The selected square is ${frame?.[map.watch] === '1' ? 'active' : 'quiet'}.`} />
  </div>;
}

export function ReplaySignalMap({ map, step }: { map: SignalMap; step: number }) {
  return <div className="rn-map">
    <div className="rn-map-pair">
      <MapPanel map={map} frames={map.opened} open step={step} />
      <MapPanel map={map} frames={map.closed} open={false} step={step} />
    </div>
    <p>World step {step} · orange marks the gate · white marks the square you’re watching</p>
  </div>;
}
