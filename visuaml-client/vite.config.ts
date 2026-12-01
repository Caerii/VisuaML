import react from '@vitejs/plugin-react-swc';
import { pythonRuntime } from './scripts/python-runtime';

const voxelReplayApi = 'http://127.0.0.1:4181';
const proxy = {
  '/api/pocket-world-reconstruct': voxelReplayApi,
  '/api/pocket-reconstruct': voxelReplayApi,
  '/api/voxel-fork-search': voxelReplayApi,
  '/api/compiler-counterexample': voxelReplayApi,
  '/api': { target: 'http://localhost:8787', changeOrigin: true },
};

export default {
  plugins: [react(), pythonRuntime()],
  server: { proxy },
  preview: { proxy },
};
