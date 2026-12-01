export const forecastEvidence = {
  record: new URL('../../voxel-replay/release/examples/pocket-forecast-handoff/replay.json', import.meta.url).href,
  graph: new URL('../../voxel-replay/release/examples/pocket-forecast-handoff/graph.pt', import.meta.url).href,
  ir: new URL('../../voxel-replay/release/examples/pocket-forecast-handoff/graph.ir', import.meta.url).href,
};

export const forecastRecipe = 'cd visuaml-client/voxel-replay\npython tools/replay_pocket_forecast_handoff.py --example';

export interface SceneDefinition {
  id: string;
  title: string;
  question: string;
  kind: 'neuron' | 'representation' | 'verify' | 'forecast' | 'optical' | 'affine' | 'compiler' | 'workspace';
  scope: string;
  path?: string;
}

export const scenes = [
  { id: 'computation', title: 'Neural computation', question: 'How do inputs and weights become an activation?', kind: 'neuron', scope: 'Live calculation of a two-input ReLU neuron.' },
  { id: 'representation', title: 'Representation', question: 'How can a graph, matrix and program express the same operation?', kind: 'representation', scope: 'Live evaluation of one fixed 2 × 2 linear map.' },
  { id: 'architecture', title: 'Architecture', question: 'Which computations compose a transformer block?', kind: 'workspace', path: '/architectures', scope: 'Inspect the existing architecture atlas and its block-level evidence.' },
  { id: 'mechanism', title: 'Mechanism', question: 'What changes when a learned controller sees a different measurement?', kind: 'forecast', scope: 'Recorded v104 intervention on the first forecast result.' },
  { id: 'compilation', title: 'Compilation', question: 'How does a typed representation become executable code?', kind: 'compiler', scope: 'Recorded v65 staged and fused WASM cases with page hashes and a deliberate fault.' },
  { id: 'verification', title: 'Verification', question: 'How does a counterexample reveal an invalid rewrite?', kind: 'verify', scope: 'Executable illustration of scalar distributivity in JavaScript number arithmetic.' },
  { id: 'neural-machines', title: 'Neural machines', question: 'Can the same neural weights execute different programs?', kind: 'workspace', path: '/replay?lab=neural-machine', scope: 'Step through saved neural states and check the result against live WebAssembly.' },
  { id: 'memory', title: 'Memory and state', question: 'What state is needed to continue an interrupted computation?', kind: 'workspace', path: '/replay?lab=voxel-call-checkpoint.html', scope: 'Open the existing checkpoint and continuation lab.' },
  { id: 'replay', title: 'Replay', question: 'Can we follow each recorded decision back to its input and graph?', kind: 'forecast', scope: 'Recorded v104 execution, including target and follow-up timelines.' },
  { id: 'agency', title: 'Agency and control', question: 'When does a learned controller issue a second simulator request?', kind: 'forecast', scope: 'Recorded decision and coverage controls across 24 matched pairs.' },
  { id: 'optimization', title: 'Optimization', question: 'How can evidence guide a choice between implementations?', kind: 'workspace', path: '/replay?lab=dependency-fusion.html', scope: 'Compare recorded optimization histories, timings, and tradeoffs.' },
  { id: 'photonics', title: 'Photonics', question: 'How does relative phase redistribute power between two output ports?', kind: 'optical', scope: 'Live ideal lossless two-port calculation with normalized input power.' },
  { id: 'affine', title: 'One layer, two executions', question: 'How does a PyTorch projection become an optical simulation?', kind: 'affine', scope: 'Recorded Torch reference, stage values and nominal gain perturbation.' },
  { id: 'frontier', title: 'Research frontier', question: 'Which claims have evidence and where do the experiments stop?', kind: 'workspace', path: '/research/knowledge', scope: 'Open the research knowledge graph.' },
] satisfies SceneDefinition[];

export const playlists = {
  general: ['computation', 'representation', 'architecture', 'mechanism', 'compilation', 'verification', 'affine', 'replay', 'frontier'],
  photonics: ['representation', 'compilation', 'verification', 'photonics', 'affine', 'replay', 'frontier'],
  research: ['mechanism', 'neural-machines', 'memory', 'replay', 'agency', 'optimization', 'frontier'],
};

export const speakerNotes: Record<string, string> = {
  computation: 'Start with A = 1 and B = 2. Move A upward through the point where the activation turns on, then change the weight to move that threshold.',
  representation: 'Use the same inputs in all three views. Track the coefficients in the first row of the matrix through the first graph output and the first program expression.',
  architecture: 'Open one decoder block and point out where attention, normalization, residual connections and the MLP appear in the atlas.',
  mechanism: 'Hold the closed world fixed and switch from natural to paired feedback. Compare Wait arrival with shown arrival before revealing the dispatch result.',
  compilation: 'Compare the staged and fused instruction counts for the same recorded case. Reveal the page digest before selecting fault injection.',
  verification: 'Choose the mutant rewrite. It agrees at A = 1. Move A to 2 to show a concrete counterexample.',
  'neural-machines': 'Open Pocket Tape and step a transition. Point to the head, the current state and the symbol written by the rule.',
  memory: 'Inspect a continuation checkpoint, then connect its saved state to the next instruction after resume.',
  replay: 'Use pair 1 and compare the first successful tick across the closed and open worlds. Open the provenance panel to show the pinned graph.',
  agency: 'Compare natural, later and insufficient-coverage conditions. The dispatch changes with the feedback presented and stops before forecast execution when coverage is insufficient.',
  optimization: 'Open Dependency fusion and compare one saved instruction-count improvement with its separate timing evidence.',
  photonics: 'Set relative phase to 0, 90 and 180 degrees. Relate the outputs to constructive interference, equal splitting and destructive interference in port 1.',
  affine: 'Show the recorded Torch reference and nominal agreement. Apply the gain perturbation and check its error against the displayed bound.',
  frontier: 'Choose one supported research claim and trace it to its evidence. Identify the workload and verification boundary.',
};
