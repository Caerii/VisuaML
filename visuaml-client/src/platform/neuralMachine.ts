import archive from './neuralMachineEvidence.json';

export const programLabels: Record<string, string> = {
  identity: 'Return the input',
  affine: 'Add a constant',
  quadratic: 'Square and subtract 3',
  locals_tee: 'Store and reuse a value',
  eqz: 'Test for zero',
  less_than: 'Check a lower threshold',
  greater_than_drop: 'Check an upper threshold',
};

const opcodes = ['i32.const', 'local.get', 'local.set', 'local.tee', 'i32.add', 'i32.sub',
  'i32.mul', 'i32.eqz', 'i32.lt_s', 'i32.gt_s', 'drop', 'end'] as const;
type Opcode = typeof opcodes[number];
const pcWidth = 33;
const stackWidth = 16;
const localWidth = 5;
const domain = 2 ** 24;
type Vector = Float64Array;

function oneHot(width: number, index: number): Vector {
  const values = new Float64Array(width);
  if (index >= 0 && index < width) values[index] = 1;
  return values;
}

const pcShift = Array.from({ length: pcWidth }, (_, i) => oneHot(pcWidth, i + 1));
const depthPush = Array.from({ length: stackWidth + 1 }, (_, i) => oneHot(stackWidth + 1, i + 1));
const depthPop = Array.from({ length: stackWidth + 1 }, (_, i) => oneHot(stackWidth + 1, i - 1));
const topAt = Array.from({ length: stackWidth + 1 }, (_, i) => oneHot(stackWidth, i - 1));
const secondAt = Array.from({ length: stackWidth + 1 }, (_, i) => oneHot(stackWidth, i - 2));
const pushAt = Array.from({ length: stackWidth + 1 }, (_, i) => oneHot(stackWidth, i));

const binary = new Set<Opcode>(['i32.add', 'i32.sub', 'i32.mul', 'i32.lt_s', 'i32.gt_s']);
const controls = opcodes.map((op) => Float64Array.of(
  Number(op === 'i32.const' || op === 'local.get'),
  Number(binary.has(op) || op === 'local.set' || op === 'drop'),
  Number(binary.has(op)), Number(op === 'i32.eqz'),
  Number(op === 'local.set' || op === 'local.tee'), Number(op === 'end'),
));

function dot(left: Vector, right: Vector) {
  let total = 0;
  for (let i = 0; i < left.length; i++) total += left[i] * right[i];
  return total;
}

function mix(vector: Vector, rows: Vector[]): Vector {
  const result = new Float64Array(rows[0].length);
  for (let row = 0; row < rows.length; row++) {
    const source = rows[row];
    for (let column = 0; column < result.length; column++) result[column] += vector[row] * source[column];
  }
  return result;
}

const relu = (value: number) => Math.max(0, value);
const positive = (value: number) => relu(value) - relu(value - 1);
function candidates(immediate: number, local: number, top: number, second: number) {
  return Float64Array.of(immediate, local, 0, 0, second + top, second - top,
    relu(top) * second - relu(-top) * second, relu(1 - relu(top) - relu(-top)),
    positive(top - second), positive(second - top), 0, 0);
}

function validInteger(value: number) {
  return Number.isSafeInteger(value) && Math.abs(value) <= domain;
}

export const machinePrograms = archive.programs.map((program) => {
  const steps = program.traces[0].steps;
  const instructions = steps.map((step) => {
    const opcode = step.operation as Opcode;
    const index = opcodes.indexOf(opcode);
    if (index < 0) throw new Error('The archive contains an unsupported instruction.');
    return { opcode, index, argument: step.argument,
      immediate: opcode === 'i32.const' ? step.argument! : 0,
      local: opcode.startsWith('local.') ? step.argument! : -1,
    };
  });
  return {
    ...program,
    instructions,
    locals: steps[0].locals.length,
    tokens: {
      opcode: Array.from({ length: pcWidth }, (_, i) => oneHot(opcodes.length, instructions[i]?.index ?? -1)),
      immediate: Float64Array.from({ length: pcWidth }, (_, i) => instructions[i]?.immediate ?? 0),
      local: Array.from({ length: pcWidth }, (_, i) => oneHot(localWidth, instructions[i]?.local ?? -1)),
    },
  };
});
export type MachineProgram = typeof machinePrograms[number];
export type MachineMode = 'dense' | 'indexed';
export interface MachineFrame {
  pc: number;
  stack: number[];
  locals: number[];
  write: number;
  candidates: number[];
}

function checkInput(input: number) {
  if (!Number.isInteger(input) || input < -128 || input > 127) throw new RangeError('Choose an integer from −128 to 127.');
}

function copyValues(values: Vector, length: number) {
  const copy: number[] = [];
  for (let i = 0; i < length; i++) copy.push(values[i]);
  return copy;
}

function selectedCandidate(opcode: Opcode, immediate: number, local: number, top: number, second: number) {
  switch (opcode) {
    case 'i32.const': return immediate;
    case 'local.get': return local;
    case 'i32.add': return second + top;
    case 'i32.sub': return second - top;
    case 'i32.mul': return relu(top) * second - relu(-top) * second;
    case 'i32.eqz': return relu(1 - relu(top) - relu(-top));
    case 'i32.lt_s': return positive(top - second);
    case 'i32.gt_s': return positive(second - top);
    default: return 0;
  }
}

export class IndexedMachine {
  private readonly stack = new Float64Array(stackWidth);
  private readonly locals = new Float64Array(localWidth);
  private pc = 0;
  private depth = 0;
  private halted = false;

  constructor(private readonly program: MachineProgram, input: number) {
    checkInput(input);
    this.locals[0] = input;
  }

  get count() { return this.pc; }
  get done() { return this.pc === this.program.instructions.length; }

  get result() {
    if (!this.done || !this.halted || this.depth !== 1) throw new Error('The machine did not return one result.');
    return this.stack[0];
  }

  step(capture: true): MachineFrame;
  step(): undefined;
  step(capture = false): MachineFrame | undefined {
    const instruction = this.program.instructions[this.pc];
    if (!instruction) throw new Error('The program has finished.');
    const flags = controls[instruction.index];
    const push = flags[0];
    const pop = flags[1];
    const depth = this.depth;
    const top = this.stack[depth - 1] ?? 0;
    const second = this.stack[depth - 2] ?? 0;
    const local = this.locals[instruction.local] ?? 0;
    // The one-hot masks select exactly these positions. During inspection we
    // also calculate the other candidates so the selected value is visible.
    const options = capture ? candidates(instruction.immediate, local, top, second) : undefined;
    const write = options ? options[instruction.index] : selectedCandidate(instruction.opcode, instruction.immediate, local, top, second);
    const nextDepth = depth + push - pop;
    // Unchanged slots and the copied top value were already checked on entry.
    if (!validInteger(write) || nextDepth < 0 || nextDepth > stackWidth) {
      throw new Error('Value outside the bounded exact-integer contract.');
    }
    if (push) this.stack[depth] = write;
    if (flags[2]) this.stack[depth - 2] = write;
    if (flags[3]) this.stack[depth - 1] = write;
    if (pop) this.stack[depth - 1] = 0;
    if (flags[4]) this.locals[instruction.local] = top;
    this.depth = nextDepth;
    this.halted = flags[5] === 1;
    this.pc++;
    if (options) return {
      pc: this.pc, stack: copyValues(this.stack, this.depth), locals: copyValues(this.locals, this.program.locals),
      write, candidates: copyValues(options, options.length),
    };
  }
}

export function runMachine(program: MachineProgram, input: number, mode: MachineMode, capture = false) {
  const frames: MachineFrame[] = [];
  if (mode === 'indexed') {
    const machine = new IndexedMachine(program, input);
    while (!machine.done) {
      if (capture) frames.push(machine.step(true));
      else machine.step();
    }
    return { result: machine.result, frames };
  }

  checkInput(input);
  const stack = new Float64Array(stackWidth);
  const locals = new Float64Array(localWidth);
  locals[0] = input;
  let pcVector = oneHot(pcWidth, 0);
  let depthVector = oneHot(stackWidth + 1, 0);
  let depth = 0;
  let halted = false;
  for (let pc = 0; pc < program.instructions.length; pc++) {
    const flags = mix(pcVector, program.tokens.opcode);
    const [push, pop, binaryWrite, unary, localWrite, halt] = mix(flags, controls);
    const topSelector = mix(depthVector, topAt);
    const secondSelector = mix(depthVector, secondAt);
    const pushSelector = mix(depthVector, pushAt);
    const localSelector = mix(pcVector, program.tokens.local);
    const top = dot(stack, topSelector);
    const options = candidates(dot(pcVector, program.tokens.immediate), dot(locals, localSelector), top, dot(stack, secondSelector));
    const write = dot(flags, options);
    for (let i = 0; i < stackWidth; i++) {
      const writeMask = push * pushSelector[i] + binaryWrite * secondSelector[i] + unary * topSelector[i];
      stack[i] = (stack[i] * (1 - writeMask) + write * writeMask) * (1 - pop * topSelector[i]);
    }
    for (let i = 0; i < localWidth; i++) {
      const writeMask = localWrite * localSelector[i];
      locals[i] = locals[i] * (1 - writeMask) + top * writeMask;
    }
    const pushed = mix(depthVector, depthPush);
    const popped = mix(depthVector, depthPop);
    depthVector = depthVector.map((value, i) => (1 - push - pop) * value + push * pushed[i] + pop * popped[i]);
    pcVector = mix(pcVector, pcShift);
    if (pcVector.indexOf(1) !== pc + 1 || depthVector.indexOf(1) < 0) throw new Error('Invalid one-hot machine state.');
    depth = depthVector.indexOf(1);
    halted = halt === 1;
    if (!stack.every(validInteger) || !locals.every(validInteger) || depth < 0 || depth > stackWidth) {
      throw new Error('Value outside the bounded exact-integer contract.');
    }
    if (capture) frames.push({
      pc: pc + 1, stack: copyValues(stack, depth), locals: copyValues(locals, program.locals),
      write, candidates: copyValues(options, options.length),
    });
  }
  if (!halted || depth !== 1) throw new Error('The machine did not return one result.');
  return { result: stack[0], frames };
}

const modules = new Map<string, Promise<WebAssembly.Module>>();
export async function nativeMachine(program: MachineProgram) {
  let compiled = modules.get(program.id);
  if (!compiled) {
    const bytes = Uint8Array.from(program.wasm.match(/../g) ?? [], (value) => Number.parseInt(value, 16));
    compiled = WebAssembly.compile(bytes).catch((error: unknown) => { modules.delete(program.id); throw error; });
    modules.set(program.id, compiled);
  }
  return (await WebAssembly.instantiate(await compiled)).exports.run as (input: number) => number;
}

export const machineInputs = Array.from({ length: 256 }, (_, i) => i - 128);

export async function verifyMachinePrograms() {
  let states = 0;
  for (const program of machinePrograms) {
    const wasm = await nativeMachine(program);
    for (const input of machineInputs) {
      const dense = runMachine(program, input, 'dense', true);
      const indexed = runMachine(program, input, 'indexed', true);
      if (dense.result !== wasm(input) || indexed.result !== dense.result ||
        runMachine(program, input, 'indexed').result !== dense.result ||
        JSON.stringify(dense.frames) !== JSON.stringify(indexed.frames)) {
        throw new Error(`The paths disagree for ${program.id} at input ${input}.`);
      }
      const archived = program.traces.find((trace) => trace.input === input);
      if (archived && archived.steps.some((step, index) =>
        JSON.stringify(step.stack) !== JSON.stringify(dense.frames[index].stack) ||
        JSON.stringify(step.locals) !== JSON.stringify(dense.frames[index].locals))) {
        throw new Error(`The browser trace differs from the saved trace for ${program.id} at input ${input}.`);
      }
      states += dense.frames.length;
    }
  }
  return states;
}
