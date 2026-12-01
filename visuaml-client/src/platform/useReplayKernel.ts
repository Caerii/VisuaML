import { useEffect, useRef } from 'react';
import type { KernelRequest, KernelResult } from './replayKernel.worker';

interface PendingRun {
  id: number;
  timer: ReturnType<typeof setTimeout>;
  resolve: (result: KernelResult) => void;
  reject: (error: Error) => void;
}

export function useReplayKernel() {
  const worker = useRef<Worker | null>(null);
  const pending = useRef<PendingRun | null>(null);
  const nextId = useRef(0);

  function dispose(message: string) {
    worker.current?.terminate();
    worker.current = null;
    const run = pending.current;
    pending.current = null;
    if (run) {
      clearTimeout(run.timer);
      run.reject(new Error(message));
    }
  }

  useEffect(() => () => dispose('Notebook closed.'), []);

  function run(code: string, recordJson?: string): Promise<KernelResult> {
    if (pending.current) return Promise.reject(new Error('Python is already running a cell.'));
    const cold = worker.current === null;
    if (!worker.current) {
      const thread = new Worker(new URL('./replayKernel.worker.ts', import.meta.url), { type: 'module' });
      worker.current = thread;
      thread.onmessage = (event: MessageEvent<KernelResult>) => {
        const active = pending.current;
        if (worker.current !== thread || active?.id !== event.data.id) return;
        clearTimeout(active.timer);
        pending.current = null;
        active.resolve(event.data);
      };
      thread.onerror = (event) => {
        if (worker.current === thread) dispose(event.message || 'The Python worker could not start.');
      };
    }
    const thread = worker.current;
    const id = ++nextId.current;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => dispose('Python timed out. Run the earlier cells again to rebuild state.'), cold ? 45000 : 15000);
      pending.current = { id, timer, resolve, reject };
      thread.postMessage({ id, code, recordJson } satisfies KernelRequest);
    });
  }

  return { run, dispose };
}
