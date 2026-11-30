import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { TensorDisplay } from '../ui/LandingPage/TensorDisplay';
import './landing.css';

const github = 'https://github.com/Caerii/VisuaML';

const steps = [
  {
    id: 'trace',
    title: 'Follow the tensor flow.',
    label: 'Trace the model',
    description: 'PyTorch FX traces a supported model into a graph. Operations become nodes, and tensor edges show the shapes flowing between them.',
    detail: 'The graph shows the four inputs and three outputs of the projection used in our optical example.',
    caption: 'A rectangular affine layer · 4 inputs, 3 outputs',
  },
  {
    id: 'compose',
    title: 'See how the pieces fit.',
    label: 'Inspect composition',
    description: 'Shapes describe what each operation consumes and produces. In a categorical representation, those interfaces tell you which operations can be composed.',
    detail: 'The highlighted paths show the four terms that contribute to the first output. Add the bias after the weighted sum.',
    caption: 'One output · weights, inputs and bias',
  },
  {
    id: 'compare',
    title: 'Change the implementation.',
    label: 'Compare executions',
    description: 'The same projection can be factored into two rotations with independent gains between them. The optical simulator crops the result and adds the original bias on the host.',
    detail: 'Open the full experiment to scrub the recorded stages and compare the nominal result with PyTorch.',
    caption: 'Optical simulation · four modes, three output coordinates',
  },
];

const workspaces = [
  { title: 'Explore together', copy: 'Pan, zoom and inspect 3D tensor shape previews in Studio. Yjs syncs the graph document, live cursors and presence over WebSockets.', action: 'Open Studio', route: '/studio', type: 'collaborate' },
  { title: 'Export its structure', copy: 'Translate a traced graph into an open hypergraph. Export JSON, Rust macros, or a categorical analysis for downstream tools.', action: 'Read the docs', route: '/docs', type: 'export' },
  { title: 'Inspect the evidence', copy: 'Compare two executions of the same layer, explore a compiler transformation, or replay a learned controller’s decisions.', action: 'Open research', route: '/research', type: 'evidence' },
];

function LandingNav() {
  return <header className="vl-header">
    <div className="vl-nav vl-bound">
      <Link className="vl-brand" to="/"><img src="/visuaml_logo.png" alt="VisuaML" /></Link>
      <nav aria-label="Main navigation">
        <a href="#how-it-works">How it works</a>
        <Link to="/research">Research</Link>
        <Link to="/docs">Docs</Link>
      </nav>
      <Link to="/studio" className="vl-button vl-button-quiet">Open Studio <span aria-hidden="true">↗</span></Link>
    </div>
  </header>;
}

function LabFigure({ phase, hero = false }: { phase: number; hero?: boolean }) {
  const step = steps[phase];

  return <figure className={`vl-figure ${hero ? 'vl-figure-hero' : ''}`}>
    <div className="vl-figure-top">
      <span><span className="vl-indicator" aria-hidden="true" /> projection</span>
      <span>{phase === 2 ? 'Optical plan' : 'PyTorch / float64'}</span>
    </div>
    <TensorDisplay key={phase} phase={phase} label={step.caption} />
    <figcaption>{step.caption}</figcaption>
  </figure>;
}

function ScrollStory() {
  const track = useRef<HTMLDivElement>(null);
  const [phase, setPhase] = useState(0);

  useEffect(() => {
    const items = Array.from(track.current?.querySelectorAll<HTMLElement>('[data-step]') ?? []);
    if (!items.length) return;
    let frame = 0;
    function update() {
      const guide = Math.min(window.innerHeight * .52, 440);
      const next = items.findIndex((item) => item.getBoundingClientRect().bottom > guide);
      setPhase(next < 0 ? items.length - 1 : next);
    }
    function schedule() {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(update);
    }
    update();
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', schedule);
    };
  }, []);

  return <section className="vl-section vl-bound" id="how-it-works" aria-labelledby="vl-story-title">
    <div className="vl-section-head">
      <p className="vl-label">How it works</p>
      <h2 id="vl-story-title">One computation, three views.</h2>
      <p>Follow a single linear layer from the original graph to its typed interfaces and an optical simulation.</p>
    </div>
    <div ref={track} className="vl-story">
      <div className="vl-story-display" data-phase={phase}>
        <LabFigure phase={phase} />
        <nav aria-label="Computation stages" className="vl-stage-links">
          {steps.map((step, index) => <a href={`#${step.id}`} key={step.id} aria-current={phase === index ? 'step' : undefined}>{step.label}</a>)}
        </nav>
      </div>
      <div className="vl-story-steps">
        {steps.map((step, index) => <article key={step.id} id={step.id} data-step={index} data-current={phase === index}>
          <p className="vl-label">{step.label}</p>
          <h3>{step.title}</h3>
          <p>{step.description}</p>
          <p className="vl-detail">{step.detail}</p>
          {index === 2 && <Link className="vl-text-link" to="/computations/affine">Explore the projection <span aria-hidden="true">↗</span></Link>}
        </article>)}
      </div>
    </div>
  </section>;
}

export function LandingPage() {
  return <div className="vl-home">
    <LandingNav />
    <main>
      <section className="vl-hero">
        <div className="vl-bound vl-hero-grid">
          <div className="vl-hero-copy">
            <p className="vl-label">Collaborative PyTorch visualization</p>
            <h1>Visualize neural networks <em>with category theory.</em></h1>
            <p className="vl-lede">Trace a model, follow tensor shapes, and explore the architecture together. Inspect how operations compose and export that structure for deeper analysis.</p>
            <div className="vl-actions">
              <Link className="vl-button vl-button-primary" to="/studio">Open Studio <span aria-hidden="true">↗</span></Link>
              <a className="vl-text-link" href="#how-it-works">See how it works <span aria-hidden="true">↓</span></a>
            </div>
            <a className="vl-source" href={github}>Open source under MIT <span aria-hidden="true">↗</span></a>
          </div>
          <LabFigure phase={0} hero />
        </div>
      </section>

      <ScrollStory />

      <section className="vl-section vl-bound vl-workspace" id="what-is-this" aria-labelledby="vl-work-title">
        <div className="vl-section-head" id="the-problem">
          <p className="vl-label">The workspace</p>
          <h2 id="vl-work-title">From a model file to a shared investigation.</h2>
          <p>Architecture, tensor flow and composition are hard to follow in source code alone. VisuaML puts them in a graph your team can inspect and export.</p>
        </div>
        <div className="vl-card-grid">{workspaces.map((work) => <article className="vl-card" key={work.type}>
          <div className={`vl-card-mark vl-card-mark-${work.type}`} aria-hidden="true"><i /><i /><i /></div>
          <h3>{work.title}</h3><p>{work.copy}</p>
          <Link className="vl-text-link" to={work.route}>{work.action} <span aria-hidden="true">↗</span></Link>
        </article>)}</div>
      </section>

      <section className="vl-section vl-bound vl-research" id="what-we-are-building" aria-labelledby="vl-research-title">
        <div>
          <p className="vl-label">Research direction</p>
          <h2 id="vl-research-title">Build with typed computation.</h2>
          <p>We’re exploring type-safe architecture search across frameworks, from individual attention blocks to full transformers. That work includes a reusable library of composable primitives, static evaluation with catgrad, and collaborative interpretability.</p>
          <Link className="vl-text-link" to="/roadmap">Read the roadmap <span aria-hidden="true">↗</span></Link>
        </div>
        <div className="vl-research-links">
          <Link to="/computations/affine"><span>Optical projection</span><small>Follow one layer through two executions</small><span aria-hidden="true">↗</span></Link>
          <Link to="/replay"><span>Pocket forecast replay</span><small>Inspect a recorded intervention</small><span aria-hidden="true">↗</span></Link>
          <Link to="/tour"><span>Guided tour</span><small>Explore computation, compilation and evidence</small><span aria-hidden="true">↗</span></Link>
        </div>
      </section>

      <section className="vl-section vl-bound vl-end" id="get-started" aria-labelledby="vl-end-title">
        <h2 id="vl-end-title">Bring a model. Follow the computation.</h2>
        <p>Studio’s bundled demos run in the browser. To trace your own PyTorch <code>.py</code> file or export a categorical graph, start the local API and Python backend. Live collaboration needs the WebSocket service.</p>
        <div className="vl-actions">
          <Link className="vl-button vl-button-primary" to="/studio">Open Studio <span aria-hidden="true">↗</span></Link>
          <Link className="vl-text-link" to="/library">Run locally <span aria-hidden="true">↗</span></Link>
        </div>
      </section>
    </main>
    <footer className="vl-bound vl-footer">
      <Link className="vl-brand" to="/"><img src="/visuaml_logo.png" alt="VisuaML" /></Link>
      <nav aria-label="Footer"><Link to="/docs">Documentation</Link><Link to="/present">Presentations</Link><a href={github}>GitHub ↗</a></nav>
    </footer>
  </div>;
}
