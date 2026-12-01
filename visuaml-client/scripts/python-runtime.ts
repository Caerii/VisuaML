import { createReadStream } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import type { Plugin } from 'vite';

const require = createRequire(import.meta.url);
const root = dirname(require.resolve('pyodide'));
const directory = 'python-runtime';
const files: Record<string, string> = {
  'pyodide.mjs': 'text/javascript',
  'pyodide.asm.mjs': 'text/javascript',
  'pyodide.asm.wasm': 'application/wasm',
  'pyodide-lock.json': 'application/json',
  'python_stdlib.zip': 'application/zip',
};

export function pythonRuntime(): Plugin {
  return {
    name: 'visuaml-python-runtime',
    configureServer(server) {
      server.middlewares.use('/' + directory, (request, response, next) => {
        const file = request.url?.split('?')[0].slice(1);
        if (file === undefined || !Object.hasOwn(files, file)) return next();
        response.setHeader('Content-Type', files[file]);
        createReadStream(join(root, file)).pipe(response);
      });
    },
    async generateBundle() {
      for (const file of Object.keys(files)) {
        this.emitFile({ type: 'asset', fileName: directory + '/' + file, source: await readFile(join(root, file)) });
      }
    },
  };
}
