import { lazy, Suspense } from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { Examples, Library, PlatformFrame, Tour } from './platform/Platform';
import { ComputationPage } from './platform/Computation';
import { MainApp } from './MainApp';
import { DocsPage } from './ui/DocsPage';
import { CompilerLabPage } from './ui/CompilerLab/CompilerLabPage';
import { ArchitectureAtlasPage } from './ui/ArchitectureAtlas/ArchitectureAtlasPage';
import { RoadmapPage } from './ui/Roadmap/RoadmapPage';
import { ResearchEvidencePage } from './ui/ResearchEvidence/ResearchEvidencePage';
import { ResearchLibraryPage } from './ui/ResearchEvidence/ResearchLibraryPage';
import { ResearchKnowledgePage } from './ui/ResearchEvidence/ResearchKnowledgePage';

import { LandingPage } from './pages/LandingPage';

const ReplayNotebook = lazy(() => import('./platform/ReplayNotebook'));
const NeuralMachineStory = lazy(() => import('./platform/NeuralMachineStory'));

function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/tour/:chapter?" element={<PlatformFrame><Tour /></PlatformFrame>} />
        <Route path="/computations/affine" element={<PlatformFrame><ComputationPage /></PlatformFrame>} />
        <Route path="/examples" element={<PlatformFrame><Examples /></PlatformFrame>} />
        <Route path="/replay" element={<PlatformFrame><Suspense fallback={<p className="vm-main" role="status">Opening replay notebooks…</p>}><ReplayNotebook /></Suspense></PlatformFrame>} />
        <Route path="/research/neural-machine" element={<PlatformFrame><Suspense fallback={<p className="vm-main" role="status">Loading the neural machine…</p>}><NeuralMachineStory /></Suspense></PlatformFrame>} />
        <Route path="/present" element={<PlatformFrame><Tour present /></PlatformFrame>} />
        <Route path="/interpretability" element={<PlatformFrame><Tour fixed="mechanism" /></PlatformFrame>} />
        <Route path="/photonics" element={<PlatformFrame><Tour fixed="photonics" /></PlatformFrame>} />
        <Route path="/studio" element={<MainApp />} />
        <Route path="/library" element={<PlatformFrame><Library /></PlatformFrame>} />
        <Route path="/app" element={<MainApp />} />
        <Route path="/docs" element={<PlatformFrame><DocsPage /></PlatformFrame>} />
        <Route path="/compiler" element={<PlatformFrame><CompilerLabPage /></PlatformFrame>} />
        <Route path="/architectures" element={<PlatformFrame><ArchitectureAtlasPage /></PlatformFrame>} />
        <Route path="/roadmap" element={<PlatformFrame><RoadmapPage /></PlatformFrame>} />
        <Route path="/research" element={<PlatformFrame><ResearchEvidencePage /></PlatformFrame>} />
        <Route path="/research/library" element={<PlatformFrame><ResearchLibraryPage /></PlatformFrame>} />
        <Route path="/research/knowledge" element={<PlatformFrame><ResearchKnowledgePage /></PlatformFrame>} />
      </Routes>
    </Router>
  );
}

export default App;
