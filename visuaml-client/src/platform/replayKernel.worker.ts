import type { PyodideInterface } from 'pyodide';

export interface KernelRequest {
  id: number;
  code: string;
  recordJson?: string;
}

export interface KernelResult {
  id: number;
  ready: boolean;
  stdout: string;
  stderr: string;
  value: string;
  error: string;
  trace: string;
  comparison: string;
}

const setup = `
import json as _notebook_json

def timeline(**tracks):
    """Show matching ticks or steps in each named sequence."""
    global _notebook_trace
    _notebook_trace = _notebook_json.dumps([
        {"label": name.replace("_", " "), "values": [str(value)[:36] for value in list(values)[:32]]}
        for name, values in list(tracks.items())[:6]
    ])

def compare(headers, rows):
    """Display a small table returned by this cell."""
    global _notebook_comparison
    _notebook_comparison = _notebook_json.dumps({
        "headers": [str(value)[:60] for value in list(headers)[:6]],
        "rows": [[str(value)[:100] for value in list(row)[:6]] for row in list(rows)[:16]]
    })

record = None
`;

let runtime: Promise<PyodideInterface> | undefined;

async function startPython() {
  const directory = new URL('/python-runtime/', self.location.origin);
  const url = new URL('pyodide.mjs', directory).href;
  const { loadPyodide } = await import(/* @vite-ignore */ url) as typeof import('pyodide');
  const python = await loadPyodide({ indexURL: directory.href });
  python.runPython(setup);
  return python;
}

self.addEventListener('message', async (event: MessageEvent<KernelRequest>) => {
  const { id, code, recordJson } = event.data;
  const result: KernelResult = { id, ready: false, stdout: '', stderr: '', value: '', error: '', trace: '', comparison: '' };
  try {
    runtime ??= startPython().catch((error: unknown) => {
      runtime = undefined;
      throw error;
    });
    const python = await runtime;
    result.ready = true;
    python.setStdout({ batched: (line) => { result.stdout = (result.stdout + line + '\n').slice(0, 16000); } });
    python.setStderr({ batched: (line) => { result.stderr = (result.stderr + line + '\n').slice(0, 16000); } });
    python.globals.set('_notebook_trace', '');
    python.globals.set('_notebook_comparison', '');
    if (recordJson !== undefined) {
      python.globals.set('_notebook_record_json', recordJson);
      python.runPython('record = _notebook_json.loads(_notebook_record_json)\ndel _notebook_record_json');
    }
    const value: unknown = await python.runPythonAsync(code, { filename: 'notebook-cell.py' });
    if (value !== undefined && value !== null) result.value = String(value).slice(0, 16000);
    if (value && typeof value === 'object' && 'destroy' in value && typeof value.destroy === 'function') value.destroy();
    const trace: unknown = python.globals.get('_notebook_trace');
    if (typeof trace === 'string' && trace.length < 24000) result.trace = trace;
    const comparison: unknown = python.globals.get('_notebook_comparison');
    if (typeof comparison === 'string' && comparison.length < 16000) result.comparison = comparison;
  } catch (error) {
    result.error = String(error).slice(0, 16000);
  }
  self.postMessage(result);
});
