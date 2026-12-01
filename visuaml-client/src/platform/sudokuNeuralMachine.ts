import { CausalWords, type HistoryIndex } from './causalWords';
import { nonzero, positive, relu } from './fixedMachineGates';
import { decodeSudoku } from './sudokuTraceWasm';

export function prepareSudokuMachine(bytes: Uint8Array<ArrayBuffer>) {
  const { program, locals } = decodeSudoku(bytes);
  const controls: { open: number; alternative?: number; end?: number }[] = [];
  const routes = program.map((instruction, pc) => ({
    ...instruction, next: pc + 1, target: pc + 1, frame: -1,
  }));
  const frames: typeof controls = [];
  const branchFrames = new Map<number, typeof frames[number]>();
  routes.forEach((route, pc) => {
    switch (route.opcode) {
      case 'block': case 'loop': case 'if': {
        const frame = { open: pc };
        frames.push(frame);
        controls.push(frame);
        break;
      }
      case 'else': {
        const frame = frames.at(-1);
        if (!frame || routes[frame.open].opcode !== 'if') throw new Error('Unexpected else in Sudoku.');
        frame.alternative = pc;
        break;
      }
      case 'end': {
        if (pc === routes.length - 1) break;
        const frame = frames.pop();
        if (!frame) throw new Error('Unexpected end in Sudoku.');
        frame.end = pc;
        break;
      }
      case 'br': case 'br_if': {
        const frame = frames.at(-1 - route.operand!);
        if (!frame) throw new Error('Sudoku branch targets an unsupported frame.');
        branchFrames.set(pc, frame);
        break;
      }
    }
  });
  if (frames.length) throw new Error('Unterminated Sudoku control frame.');
  for (const { open, alternative, end } of controls) {
    if (end === undefined) throw new Error('Sudoku control frame has no end.');
    routes[open].target = (alternative ?? end) + 1;
    if (alternative !== undefined) routes[alternative].next = end + 1;
  }
  for (const [pc, frame] of branchFrames) {
    routes[pc].frame = frame.open;
    routes[pc].target = routes[frame.open].opcode === 'loop' ? frame.open + 1 : frame.end! + 1;
  }
  return { routes, locals };
}

export type SudokuMachineProgram = ReturnType<typeof prepareSudokuMachine>;
export interface SudokuMemoryAccess {
  kind: 'read' | 'write';
  address: number;
  value: number;
  commit: number;
}

export class SudokuNeuralMachine {
  private readonly saved: CausalWords;
  private readonly stack: CausalWords;
  private readonly depths: CausalWords;
  private readonly page: CausalWords;
  private readonly history = new Uint16Array(8);
  private readonly counts: Uint32Array;
  private depth = 0;
  private pc = 0;
  visits = 0;
  writes = 0;
  reversals = 0;
  result: number | undefined;
  move?: { cell: number; digit: number; undo: boolean; at: number };
  private memoryKind: SudokuMemoryAccess['kind'] = 'read';
  private memoryAddress = -1;
  private memoryValue = 0;
  private memoryCommit = 0;

  constructor(
    private readonly program: SudokuMachineProgram,
    memory: DataView<ArrayBuffer>,
    blanks: number,
    index: HistoryIndex = 'direct',
    private readonly visitSite?: (pc: number) => void,
  ) {
    if (memory.byteLength !== 65536) throw new Error('Expected one Sudoku memory page.');
    const words = Int32Array.from({ length: memory.byteLength / 4 }, (_, word) => memory.getInt32(word * 4, true));
    this.page = new CausalWords(words.length, index, words);
    this.saved = new CausalWords(program.locals, index, Int32Array.of(blanks));
    this.stack = new CausalWords(32, index);
    this.depths = new CausalWords(program.routes.length, index);
    this.counts = new Uint32Array(program.routes.length);
  }

  get workingStack() { return this.stack.snapshot(this.depth); }
  get locals() { return this.saved.snapshot(); }
  get grid() { return this.page.snapshot(81).join(''); }
  get memoryCommits() { return this.page.commits; }

  copyPageTo(memory: DataView<ArrayBuffer>) {
    if (memory.byteLength !== this.page.size * 4) throw new RangeError('Sudoku page size mismatch.');
    for (let word = 0; word < this.page.size; word++) memory.setInt32(word * 4, this.page.read(word), true);
  }

  get memoryAccess(): SudokuMemoryAccess | undefined {
    if (this.memoryAddress >= 0) return {
      kind: this.memoryKind, address: this.memoryAddress, value: this.memoryValue, commit: this.memoryCommit,
    };
  }
  get recent() {
    const start = Math.max(0, this.visits - this.history.length);
    return Array.from({ length: this.visits - start }, (_, index) => this.program.routes[this.history[(start + index) % this.history.length]]);
  }
  get frequencies() {
    const grouped = new Map<string, number>();
    this.counts.forEach((count, index) => {
      const { opcode } = this.program.routes[index];
      if (count) grouped.set(opcode, (grouped.get(opcode) ?? 0) + count);
    });
    return Array.from(grouped, ([opcode, visits]) => ({ opcode, visits })).sort((a, b) => b.visits - a.visits);
  }

  advance(limit: number) {
    const { routes } = this.program;
    const { stack, saved, depths, page, counts, history } = this;
    let { pc, depth, visits } = this;
    const until = visits + limit;
    while (this.result === undefined && visits < until) {
      const route = routes[pc];
      const next = route.next;
      const operand = route.operand ?? 0;
      // The row indexed by the current instruction activates exactly one
      // transition. Structured targets are the indexed form of fixed PC masks.
      if (route.code !== 0x05 && route.code !== 0x0b) {
        history[visits & 7] = pc;
        counts[pc]++;
        visits++;
        this.visitSite?.(pc);
      }
      switch (route.code) {
        case 0x02: case 0x03:
          depths.commit(pc, depth);
          break;
        case 0x04: {
          const on = nonzero(stack.read(--depth));
          depths.commit(pc, depth);
          pc = on * next + (1 - on) * route.target;
          continue;
        }
        case 0x0c:
          depth = depths.read(route.frame);
          pc = route.target;
          continue;
        case 0x0d: {
          const on = nonzero(stack.read(--depth));
          depth += on * (depths.read(route.frame) - depth);
          pc = next + on * (route.target - next);
          continue;
        }
        case 0x0b:
          // The final code delimiter also permits a normal function return.
          if (next === routes.length) this.result = stack.read(--depth);
          break;
        case 0x0f:
          this.result = stack.read(--depth);
          break;
        case 0x20: stack.commit(depth++, saved.read(operand)); break;
        case 0x21: saved.commit(operand, stack.read(--depth)); break;
        case 0x28: {
          const address = (stack.read(depth - 1) >>> 0) + operand;
          if (address >= 65536 || address % 4) throw new RangeError('Expected an aligned Sudoku load.');
          const word = address / 4;
          const value = page.read(word);
          stack.commit(depth - 1, value);
          this.memoryCommit = page.winner(word);
          this.memoryKind = 'read';
          this.memoryAddress = address;
          this.memoryValue = value;
          break;
        }
        case 0x36: {
          const value = stack.read(--depth);
          const address = (stack.read(--depth) >>> 0) + operand;
          if (address >= 65536 || address % 4) throw new RangeError('Expected an aligned Sudoku store.');
          const word = address / 4;
          if (address < 324) {
            const undo = value === 0;
            this.move = { cell: word, digit: undo ? page.read(word) : value, undo, at: visits };
            if (undo) this.reversals++;
            else this.writes++;
          }
          this.memoryCommit = page.commit(word, value);
          this.memoryKind = 'write';
          this.memoryAddress = address;
          this.memoryValue = value;
          break;
        }
        case 0x41: stack.commit(depth++, operand); break;
        case 0x45: stack.commit(depth - 1, 1 - nonzero(stack.read(depth - 1))); break;
        case 0x48: stack.commit(depth - 2, positive(stack.read(depth - 1) - stack.read(depth - 2))); depth--; break;
        case 0x4a: stack.commit(depth - 2, positive(stack.read(depth - 2) - stack.read(depth - 1))); depth--; break;
        case 0x6a: stack.commit(depth - 2, stack.read(depth - 2) + stack.read(depth - 1)); depth--; break;
        case 0x6b: stack.commit(depth - 2, stack.read(depth - 2) - stack.read(depth - 1)); depth--; break;
        case 0x6c: {
          const top = stack.read(--depth);
          const left = stack.read(depth - 1);
          stack.commit(depth - 1, Math.imul(relu(top), left) - Math.imul(relu(-top), left));
          break;
        }
      }
      if (depth < 0 || depth > stack.size) throw new Error('Sudoku exceeded the machine stack bounds.');
      pc = next;
    }
    this.pc = pc;
    this.depth = depth;
    this.visits = visits;
  }
}
