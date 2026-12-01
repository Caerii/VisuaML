import { describe, expect, it } from 'vitest';
import { IndexedMachine, machinePrograms, runMachine, verifyMachinePrograms } from './neuralMachine';

describe('fixed neural machine', () => {
  it('matches dense and indexed states, archived samples, and native WASM throughout the signed-byte domain', async () => {
    await expect(verifyMachinePrograms()).resolves.toBe(8704);
  });

  it('rejects inputs outside the checked domain', () => {
    expect(() => runMachine(machinePrograms[0], 128, 'indexed')).toThrow(RangeError);
    expect(() => runMachine(machinePrograms[0], .5, 'dense')).toThrow(RangeError);
  });

  it('counts actual steps, preserves memory snapshots, and produces a result only at the end', () => {
    const program = machinePrograms[2];
    const run = new IndexedMachine(program, 3);
    expect(run.count).toBe(0);
    expect(() => run.result).toThrow();
    const first = run.step(true);
    expect(first).toMatchObject({ pc: 1, stack: [3], locals: [3] });
    expect(run.step(true).stack).toEqual([3, 3]);
    expect(run.step(true).stack).toEqual([9]);
    while (!run.done) run.step();
    expect(run.count).toBe(program.instructions.length);
    expect(run.result).toBe(6);
    expect(first.stack).toEqual([3]);
    expect(() => run.step()).toThrow();
  });
});
