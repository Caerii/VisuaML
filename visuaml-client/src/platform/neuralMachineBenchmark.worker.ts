import { machineInputs, machinePrograms, runMachine, verifyMachinePrograms, type MachineMode } from './neuralMachine';

export interface MachineBenchmark {
  dense: number;
  indexed: number;
  samples: number;
  programs: number;
  inputs: number;
  states: number;
}

function median(values: number[]) {
  values.sort((a, b) => a - b);
  return (values[(values.length - 1) >> 1] + values[values.length >> 1]) / 2;
}

function measure(mode: MachineMode) {
  let checksum = 0;
  const start = performance.now();
  for (const program of machinePrograms) {
    for (const input of machineInputs) checksum += runMachine(program, input, mode).result;
  }
  return { duration: performance.now() - start, checksum };
}

self.addEventListener('message', async () => {
  try {
    const states = await verifyMachinePrograms();
    const rounds = 8;
    const dense: number[] = [];
    const indexed: number[] = [];
    for (let round = 0; round < rounds; round++) {
      const first = measure(round % 2 ? 'indexed' : 'dense');
      const second = measure(round % 2 ? 'dense' : 'indexed');
      if (first.checksum !== second.checksum) throw new Error('The timed results disagree.');
      dense.push((round % 2 ? second : first).duration);
      indexed.push((round % 2 ? first : second).duration);
    }
    self.postMessage({
      dense: median(dense), indexed: median(indexed), samples: rounds,
      programs: machinePrograms.length, inputs: machineInputs.length * machinePrograms.length, states,
    } satisfies MachineBenchmark);
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : 'The comparison did not finish.' });
  }
});
