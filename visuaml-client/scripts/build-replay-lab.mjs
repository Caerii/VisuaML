import { fileURLToPath } from 'node:url';
import { build } from 'vite';

const root = fileURLToPath(new URL('../voxel-replay/', import.meta.url));
await build({
  root,
  base: '/replay-lab/',
  configFile: fileURLToPath(new URL('../voxel-replay/vite.config.js', import.meta.url)),
  build: {
    outDir: fileURLToPath(new URL('../public/replay-lab/', import.meta.url)),
    emptyOutDir: true,
  },
});
