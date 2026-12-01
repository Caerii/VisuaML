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
}

export class SudokuNeuralMachine {
  readonly locals: Int32Array;
  private readonly stack = new Int32Array(32);
  private readonly depths: Int32Array;
  private readonly history = new Uint16Array(8);
  private readonly counts: Uint32Array;
  private depth = 0;
  private pc = 0;
  visits = 0;
  writes = 0;
  reversals = 0;
  result: number | undefined;
  move?: { cell: number; digit: number; undo: boolean };
  private memoryKind: SudokuMemoryAccess['kind'] = 'read';
  private memoryAddress = -1;
  private memoryValue = 0;

  constructor(
    private readonly program: SudokuMachineProgram,
    private readonly memory: DataView<ArrayBuffer>,
    blanks: number,
  ) {
    this.locals = new Int32Array(program.locals);
    this.locals[0] = blanks;
    this.depths = new Int32Array(program.routes.length);
    this.counts = new Uint32Array(program.routes.length);
  }

  get workingStack() { return Array.from(this.stack.subarray(0, this.depth)); }
  get memoryAccess(): SudokuMemoryAccess | undefined {
    if (this.memoryAddress >= 0) return { kind: this.memoryKind, address: this.memoryAddress, value: this.memoryValue };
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
    const { stack, locals, depths, memory, counts, history } = this;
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
      }
      switch (route.code) {
        case 0x02: case 0x03:
          depths[pc] = depth;
          break;
        case 0x04: {
          const on = nonzero(stack[--depth]);
          depths[pc] = depth;
          pc = on * next + (1 - on) * route.target;
          continue;
        }
        case 0x0c:
          depth = depths[route.frame];
          pc = route.target;
          continue;
        case 0x0d: {
          const on = nonzero(stack[--depth]);
          depth += on * (depths[route.frame] - depth);
          pc = next + on * (route.target - next);
          continue;
        }
        case 0x0b:
          // The final code delimiter also permits a normal function return.
          if (next === routes.length) this.result = stack[--depth];
          break;
        case 0x0f:
          this.result = stack[--depth];
          break;
        case 0x20: stack[depth++] = locals[operand]; break;
        case 0x21: locals[operand] = stack[--depth]; break;
        case 0x28: {
          const address = (stack[depth - 1] >>> 0) + operand;
          const value = memory.getInt32(address, true);
          stack[depth - 1] = value;
          this.memoryKind = 'read';
          this.memoryAddress = address;
          this.memoryValue = value;
          break;
        }
        case 0x36: {
          const value = stack[--depth];
          const address = (stack[--depth] >>> 0) + operand;
          if (address < 324 && address % 4 === 0) {
            const undo = value === 0;
            this.move = { cell: address / 4, digit: undo ? memory.getInt32(address, true) : value, undo };
            if (undo) this.reversals++;
            else this.writes++;
          }
          memory.setInt32(address, value, true);
          this.memoryKind = 'write';
          this.memoryAddress = address;
          this.memoryValue = value;
          break;
        }
        case 0x41: stack[depth++] = operand; break;
        case 0x45: stack[depth - 1] = 1 - nonzero(stack[depth - 1]); break;
        case 0x48: stack[depth - 2] = positive(stack[depth - 1] - stack[depth - 2]); depth--; break;
        case 0x4a: stack[depth - 2] = positive(stack[depth - 2] - stack[depth - 1]); depth--; break;
        case 0x6a: stack[depth - 2] += stack[depth - 1]; depth--; break;
        case 0x6b: stack[depth - 2] -= stack[depth - 1]; depth--; break;
        case 0x6c: {
          const top = stack[--depth];
          const left = stack[depth - 1];
          stack[depth - 1] = Math.imul(relu(top), left) - Math.imul(relu(-top), left);
          break;
        }
      }
      if (depth < 0 || depth > stack.length) throw new Error('Sudoku exceeded the machine stack bounds.');
      pc = next;
    }
    this.pc = pc;
    this.depth = depth;
    this.visits = visits;
  }
}
