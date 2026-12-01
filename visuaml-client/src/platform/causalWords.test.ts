import { describe, expect, it } from 'vitest';
import { CausalWords } from './causalWords';

describe.each(['direct', 'map'] as const)('%s causal index', (index) => {
  it('matches a dense masked attention scan across overwritten addresses and cutoffs', () => {
    const prompt = Int32Array.of(7, 11, 13);
    const history = new CausalWords(3, index, prompt);
    const commits = [[0, 0], [1, -9], [0, 42], [2, 8], [1, 0], [0, -3]];
    commits.forEach(([address, value]) => history.commit(address, value));
    for (let cutoff = 0; cutoff <= commits.length; cutoff++) {
      for (let address = 0; address < prompt.length; address++) {
        let score = 0;
        let expected = prompt[address];
        commits.slice(0, cutoff).forEach(([key, value], step) => {
          const candidate = (key === address ? 100 : -100) + step;
          if (candidate > score) { score = candidate; expected = value; }
        });
        expect(history.readAt(address, cutoff)).toBe(expected);
      }
    }
    prompt[2] = 99;
    expect(history.readAt(2, 0)).toBe(13);
    expect(history.read(0, 3)).toBe(-3);
    expect(history.read(2, 4)).toBe(0);
    expect(() => history.commit(3, 100)).toThrow(RangeError);
  });

  it('preserves versions across event chunks and address pages', () => {
    const address = 10_000_000;
    const history = new CausalWords(address + 1, index);
    for (let position = 1; position < 65_536; position++) history.commit(5, position);
    expect(history.commit(address, 73)).toBe(65_536);
    history.commit(address, 0);
    expect(history.read(address)).toBe(0);
    expect(history.readAt(address, 65_536)).toBe(73);
    expect(history.readAt(address, 65_535)).toBe(0);
    expect(history.read(5)).toBe(65_535);
  });
});
