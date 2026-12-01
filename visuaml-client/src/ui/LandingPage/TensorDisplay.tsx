import { useEffect, useRef } from 'react';
import { animate, type AnimationPlaybackControls } from 'framer-motion';
import record from '../../platform/affine-demo.json';

const source = record.handoff.source;
const example = record.cases[0].nominal;
const ink = '#e4eeff';
const muted = '#91a5c5';
const blue = '#8ab7ff';
const lilac = '#ceabff';

const graphPoints = {
  input: [73, 131, 189, 247],
  output: [101, 160, 219],
};

function pulse(time: number, start: number, duration: number) {
  const progress = (time - start) / duration;
  return progress >= 0 && progress <= 1 ? progress : -1;
}

function label(context: CanvasRenderingContext2D, value: string, x: number, y: number, color = muted) {
  context.fillStyle = color;
  context.font = '11px ui-monospace, monospace';
  context.fillText(value, x, y);
}

function point(context: CanvasRenderingContext2D, x: number, y: number, color: string, radius = 4) {
  context.beginPath();
  context.fillStyle = color;
  context.arc(x, y, radius, 0, Math.PI * 2);
  context.fill();
}

function wire(context: CanvasRenderingContext2D, from: number, to: number, x0: number, x1: number, color: string, alpha: number, t: number) {
  const middle = (x0 + x1) / 2;
  context.globalAlpha = alpha;
  context.strokeStyle = color;
  context.beginPath();
  context.moveTo(x0, from);
  context.bezierCurveTo(middle, from, middle, to, x1, to);
  context.stroke();
  if (t >= 0) {
    const u = 1 - t;
    const x = u ** 3 * x0 + 3 * t * u * middle + t ** 3 * x1;
    const y = (u ** 3 + 3 * t * u ** 2) * from + (3 * t ** 2 * u + t ** 3) * to;
    context.globalAlpha = .92;
    point(context, x, y, color, 2.1);
  }
  context.globalAlpha = 1;
}

function renderGraph(context: CanvasRenderingContext2D, phase: number, time: number) {
  const {input, output} = graphPoints;
  label(context, 'INPUT / 4', 32, 32);
  label(context, 'PROJECTION / W', 222, 32, blue);
  label(context, 'OUTPUT / 3', 446, 32);
  for (const [row, y] of output.entries()) {
    for (const [column, start] of input.entries()) {
      const weight = source.weight[row][column];
      const emphasis = phase === 1 && row === 0;
      const t = phase === 1 && !emphasis ? -1 : pulse(time, .05 + column * .07, .63);
      wire(context, start, y, 102, 438, weight < 0 ? lilac : blue, emphasis ? .76 : phase === 1 ? .12 : .25 + Math.abs(weight) * .41, t);
    }
  }
  input.forEach((y, i) => {
    label(context, `x${i + 1}`, 32, y + 4, ink);
    label(context, example.input[i].toFixed(2), 52, y + 4);
    point(context, 102, y, blue);
  });
  output.forEach((y, i) => {
    label(context, `y${i + 1}`, 462, y + 4, ink);
    label(context, example.reference[i].toFixed(3), 484, y + 4);
    point(context, 438, y, lilac);
  });
  label(context, phase === 1 ? 'y₁ = w₁ · x + b₁' : 'x → Wx + b → y', 203, 294, ink);
}

function renderOptical(context: CanvasRenderingContext2D, time: number) {
  const levels = [73, 131, 189, 247];
  const stages = [54, 161, 269, 377, 486];
  const stageLabels = ['INPUT', 'ROTATE', 'GAIN', 'RECOMBINE', 'OUTPUT'];
  for (const [i, x] of stages.entries()) {
    label(context, stageLabels[i], x - 22, 32, i === 2 ? lilac : muted);
    for (const [channel, y] of levels.entries()) {
      if (i === 4 && channel === 3) continue;
      if (i === 0 || i === 2) {
        const matrix = i === 0 ? record.handoff.input_unitary : record.handoff.output_unitary;
        const weights = matrix.map((row) => row[channel]);
        weights.forEach((weight, target) => {
          if (Math.abs(weight) < 0.001) return;
          const t = i === 0
            ? (channel === 0 ? pulse(time, .02, .20) : -1)
            : (target < 3 && record.handoff.scales[channel] > .001 ? pulse(time, .50, .22) : -1);
          wire(context, y, levels[target], x, stages[i + 1], weight < 0 ? lilac : blue, .15 + Math.abs(weight) * .44, t);
        });
      } else if (i === 1 || (i === 3 && channel < 3)) {
        const t = i === 1
          ? (record.handoff.scales[channel] > .001 ? pulse(time, .26, .20) : -1)
          : pulse(time, .76, .19);
        wire(context, y, y, x, stages[i + 1], i === 1 ? lilac : blue, .55, t);
      }
      point(context, x, y, i === 2 ? lilac : blue, i === 2 ? 6 : 4);
      if (i === 2) label(context, record.handoff.scales[channel].toFixed(3), x + 10, y - 10, lilac);
    }
  }
  label(context, 'Vᵀ → Σ → U → crop + bias', 170, 294, ink);
}

export function TensorDisplay({ phase, label: description, signal }: { phase: number; label: string; signal: number }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !context) return;
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
    let animation: AnimationPlaybackControls | undefined;
    let played = false;
    let visible = false;

    function draw(time: number) {
      if (!canvas || !context) return;
      context.setTransform(canvas.width / 540, 0, 0, canvas.height / 320, 0, 0);
      context.clearRect(0, 0, 540, 320);
      context.lineWidth = 1;
      if (phase === 2) renderOptical(context, time);
      else renderGraph(context, phase, time);
    }

    function refresh() {
      if (!visible || preference.matches || document.hidden) {
        animation?.stop();
        draw(-1);
        return;
      }
      if (played) return;
      played = true;
      animation = animate(0, 1, {
        duration: phase === 2 ? 2.1 : 1.6,
        ease: 'linear',
        onUpdate: draw,
        onComplete: () => draw(-1),
      });
    }

    function resize() {
      if (!canvas) return;
      const bounds = canvas.getBoundingClientRect();
      const density = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.max(1, Math.round(bounds.width * density));
      canvas.height = Math.max(1, Math.round(bounds.height * density));
      draw(-1);
    }

    resize();
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      refresh();
    });
    observer.observe(canvas);
    const resizer = new ResizeObserver(resize);
    resizer.observe(canvas);
    document.addEventListener('visibilitychange', refresh);
    preference.addEventListener('change', refresh);
    return () => {
      animation?.stop();
      observer.disconnect();
      resizer.disconnect();
      document.removeEventListener('visibilitychange', refresh);
      preference.removeEventListener('change', refresh);
    };
  }, [phase, signal]);

  return <canvas className="vl-tensor" ref={ref} role="img" aria-label={description} width={540} height={320}>
    {description}
  </canvas>;
}
