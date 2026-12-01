import type { PyodideInterface } from 'pyodide';
import type { PyDict } from 'pyodide/ffi';

export type KernelRequest = { kind: 'warm' } | { kind: 'close'; session: string } | {
  kind: 'run';
  id: number;
  session: string;
  code: string;
  recordJson?: string;
};

export interface KernelResult {
  kind: 'result';
  id: number;
  ready: boolean;
  stdout: string;
  stderr: string;
  value: string;
  error: string;
  trace: string;
  comparison: string;
  map: string;
}
export type KernelResponse = KernelResult | { kind: 'warm'; ready: boolean };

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

def signal_map(width, height, walls, gate, watch, opened, closed):
    """Save both recorded maps for the same playback control."""
    global _notebook_map
    if not (0 < width <= 32 and 0 < height <= 32):
        raise ValueError("Signal map exceeds the display limits")
    def pack(frames):
        return ["".join("1" if bit else "0" for bit in frame[:width * height]) for frame in frames[:32]]
    _notebook_map = _notebook_json.dumps({
        "width": width, "height": height, "gate": gate, "watch": watch,
        "walls": pack([walls])[0], "opened": pack(opened), "closed": pack(closed)
    })

record = None
`;

let runtime: Promise<PyodideInterface> | undefined;
const sessions = new Map<string, PyDict>();

async function startPython() {
  const directory = new URL('/python-runtime/', self.location.origin);
  const url = new URL('pyodide.mjs', directory).href;
  const { loadPyodide } = await import(/* @vite-ignore */ url) as typeof import('pyodide');
  return loadPyodide({ indexURL: directory.href });
}

function pythonRuntime() {
  return runtime ??= startPython().catch((error: unknown) => {
    runtime = undefined;
    throw error;
  });
}

self.addEventListener('message', async ({ data }: MessageEvent<KernelRequest>) => {
  const send = (message: KernelResponse) => self.postMessage(message);
  if (data.kind === 'close') {
    sessions.get(data.session)?.destroy();
    sessions.delete(data.session);
    return;
  }
  if (data.kind === 'warm') {
    try {
      await pythonRuntime();
      send({ kind: 'warm', ready: true });
    } catch {
      send({ kind: 'warm', ready: false });
    }
    return;
  }
  const { id, session, code, recordJson } = data;
  const result: KernelResult = { kind: 'result', id, ready: false, stdout: '', stderr: '', value: '', error: '', trace: '', comparison: '', map: '' };
  try {
    const python = await pythonRuntime();
    let globals = sessions.get(session);
    if (!globals) {
      globals = python.runPython('dict()') as PyDict;
      sessions.set(session, globals);
      python.runPython(setup, { globals });
    }
    result.ready = true;
    python.setStdout({ batched: (line) => { result.stdout = (result.stdout + line + '\n').slice(0, 16000); } });
    python.setStderr({ batched: (line) => { result.stderr = (result.stderr + line + '\n').slice(0, 16000); } });
    globals.set('_notebook_trace', '');
    globals.set('_notebook_comparison', '');
    globals.set('_notebook_map', '');
    if (recordJson !== undefined) {
      globals.set('_notebook_record_json', recordJson);
      python.runPython('record = _notebook_json.loads(_notebook_record_json)\ndel _notebook_record_json', { globals });
    }
    const value: unknown = await python.runPythonAsync(code, { globals, filename: 'notebook-cell.py' });
    if (value !== undefined && value !== null) result.value = String(value).slice(0, 16000);
    if (value && typeof value === 'object' && 'destroy' in value && typeof value.destroy === 'function') value.destroy();
    const trace: unknown = globals.get('_notebook_trace');
    if (typeof trace === 'string' && trace.length < 24000) result.trace = trace;
    const comparison: unknown = globals.get('_notebook_comparison');
    if (typeof comparison === 'string' && comparison.length < 16000) result.comparison = comparison;
    const map: unknown = globals.get('_notebook_map');
    if (typeof map === 'string' && map.length < 68000) result.map = map;
  } catch (error) {
    result.error = String(error).slice(0, 16000);
  }
  send(result);
});
