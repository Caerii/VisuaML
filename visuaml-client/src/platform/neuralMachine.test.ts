import { describe, expect, it } from 'vitest';
import { machinePrograms, runMachine, verifyMachinePrograms } from './neuralMachine';

describe('fixed neural machine', () => {
  it('matches dense and indexed states, archived samples, and native WASM throughout the signed-byte domain', async () => {
    await expect(verifyMachinePrograms()).resolves.toBe(8704);
  });

  it('rejects inputs outside the checked domain', () => {
    expect(() => runMachine(machinePrograms[0], 128, 'indexed')).toThrow(RangeError);
    expect(() => runMachine(machinePrograms[0], .5, 'dense')).toThrow(RangeError);
  });
});
