import { useEffect, useId } from 'react';
import type { KernelRequest, KernelResponse, KernelResult } from './replayKernel.worker';

interface PendingRun {
  id: number;
  session: string;
  timer: ReturnType<typeof setTimeout>;
  resolve: (result: KernelResult) => void;
  reject: (error: Error) => void;
}

let worker: Worker | undefined;
let pending: PendingRun | undefined;
let nextId = 0;
let warm = false;

function stopWorker(message: string) {
  worker?.terminate();
  worker = undefined;
  warm = false;
  if (pending) {
    clearTimeout(pending.timer);
    pending.reject(new Error(message));
    pending = undefined;
  }
}

function getWorker() {
  if (worker) return worker;
  const thread = new Worker(new URL('./replayKernel.worker.ts', import.meta.url), { type: 'module' });
  worker = thread;
  thread.onmessage = ({ data }: MessageEvent<KernelResponse>) => {
    if (worker !== thread) return;
    if (data.kind === 'warm') {
      warm = data.ready;
      return;
    }
    if (pending?.id !== data.id) return;
    warm = data.ready;
    clearTimeout(pending.timer);
    pending.resolve(data);
    pending = undefined;
  };
  thread.onerror = (event) => {
    if (worker === thread) stopWorker(event.message || 'The Python worker could not start.');
  };
  thread.postMessage({ kind: 'warm' } satisfies KernelRequest);
  return thread;
}

export function useReplayRuntime() {
  useEffect(() => {
    getWorker();
    return () => stopWorker('Replay closed.');
  }, []);
}

function closeSession(session: string, message: string) {
  if (pending?.session === session) stopWorker(message);
  else worker?.postMessage({ kind: 'close', session } satisfies KernelRequest);
}

export function useReplayKernel() {
  const session = useId();
  useEffect(() => () => closeSession(session, 'Notebook closed.'), [session]);

  function run(code: string, recordJson?: string): Promise<KernelResult> {
    if (pending) return Promise.reject(new Error('Python is already running a cell.'));
    const thread = getWorker();
    const id = ++nextId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => stopWorker('Python timed out. Run the earlier cells again to rebuild state.'), warm ? 15000 : 45000);
      pending = { id, session, timer, resolve, reject };
      thread.postMessage({ kind: 'run', id, session, code, recordJson } satisfies KernelRequest);
    });
  }

  return { run, dispose: (message: string) => closeSession(session, message) };
}
