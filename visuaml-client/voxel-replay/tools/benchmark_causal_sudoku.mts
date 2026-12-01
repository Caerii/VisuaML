import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { CausalWords, type HistoryIndex } from '../../src/platform/causalWords.ts';

const opcodes = [
  'input_base', 'halt', 'i32.const', 'local.get', 'local.set', 'local.tee', 'global.get', 'global.set', 'drop',
  'select', 'i32.add', 'i32.sub', 'i32.eqz', 'i32.eq', 'i32.ne', 'i32.lt_s', 'i32.lt_u', 'i32.gt_s', 'i32.gt_u',
  'i32.le_s', 'i32.le_u', 'i32.ge_s', 'i32.ge_u', 'i32.load', 'i32.load8_u', 'i32.load8_s', 'i32.load16_u',
  'i32.load16_s', 'i32.store', 'i32.store8', 'i32.store16', 'br', 'br_if', 'call', 'return', 'output',
] as const;
enum Op {
  Input, Halt, Const, Get, Set, Tee, GlobalGet, GlobalSet, Drop, Select, Add, Sub, Eqz, Eq, Ne, LtS, LtU,
  GtS, GtU, LeS, LeU, GeS, GeU, Load, Load8U, Load8S, Load16U, Load16S, Store, Store8, Store16,
  Branch, BranchIf, Call, Return, Output,
}
type Frame = { parent?: Frame; base: number; priorCommits: number; next: number; callOffset: number };

const ids = new Map<string, number>();
const names: string[] = [];
function token(name: string) {
  const id = ids.get(name);
  if (id !== undefined) return id;
  if (names.length >= 65536) throw new Error('Token vocabulary exceeds the trace encoding.');
  ids.set(name, names.length);
  return names.push(name) - 1;
}
const hex = Array.from({ length: 256 }, (_, byte) => byte.toString(16).padStart(2, '0'));
const plain = hex.map(token);
const carry = hex.map((byte) => token(byte + "'"));
const inputId = hex.map((byte, index) => token(index > 32 && index < 127 ? String.fromCharCode(index) : byte));
const outputId = hex.map((byte, index) => token(`out(${index > 32 && index < 127 ? String.fromCharCode(index) : byte})`));
const push = token('commit(+1,sts=1,bt=0)');
const discard = token('commit(-1,sts=0,bt=0)');
const store = token('commit(-2,sts=0,bt=0)');
const replace = token('commit(+0,sts=1,bt=0)');
const pair = token('commit(-1,sts=1,bt=0)');
const choice = token('commit(-2,sts=1,bt=0)');
const unchanged = token('commit(+0,sts=0,bt=0)');
const branch = token('branch_taken');
const jump = token('commit(+0,sts=0,bt=1)');
const conditionalJump = token('commit(-1,sts=0,bt=1)');
const call = token('call_commit');
const ret = token('return_commit');
const halt = token('halt');

function prepare(prefix: string[]) {
  const end = prefix.lastIndexOf('}');
  if (prefix[0] !== '{' || end < 1 || (end - 1) % 5) throw new Error('Malformed dispatch prefix.');
  const code = new Uint8Array((end - 1) / 5);
  const operands = new Uint32Array(code.length);
  for (let row = 0; row < code.length; row++) {
    const at = 1 + row * 5;
    const opcode = opcodes.indexOf(prefix[at] as typeof opcodes[number]);
    if (opcode < 0) throw new Error(`Unsupported instruction ${prefix[at]}.`);
    code[row] = opcode;
    for (let byte = 0; byte < 4; byte++) operands[row] |= Number.parseInt(prefix[at + byte + 1], 16) << (8 * byte);
  }
  const input = [];
  for (const name of prefix.slice(end + 1)) {
    if (name.startsWith('commit(')) break;
    const byte = name.length === 1 ? name.charCodeAt(0) : Number.parseInt(name, 16);
    if (!byte) break;
    input.push(byte);
  }
  input.push(0);
  return { code, operands, input, prompt: prefix.slice(0, end + 1).map(token) };
}

// The prefix supplies the instruction rows. Each transition reads only earlier
// commits. The six-byte maximum emission is the observable dispatch protocol.
function run(prefix: string[], index: HistoryIndex) {
  const start = performance.now();
  const { code, operands, input, prompt } = prepare(prefix);
  const memory = new CausalWords(10 * 1024 * 1024, index);
  const stack = new CausalWords(65536, index);
  const saved = new CausalWords(65536, index);
  const trace = new Uint16Array(8_000_000);
  trace.set(prompt);
  let head = prompt.length;
  let frame: Frame = { base: 0, priorCommits: -1, next: -1, callOffset: 0 };
  let depth = 0;
  let instructions = 0;
  let pc = 0;

  function word(value: number, count: number, marks = 0) {
    for (let lane = 0; lane < count; lane++) {
      trace[head++] = (marks & (1 << lane) ? carry : plain)[(value >>> (lane * 8)) & 255];
    }
  }
  function carries(a: number, b: number, subtract: boolean) {
    let flag = 0;
    let bits = 0;
    for (let lane = 0; lane < 4; lane++) {
      const left = (a >>> (lane * 8)) & 255;
      const right = (b >>> (lane * 8)) & 255;
      flag = Number(subtract ? left - right - flag < 0 : left + right + flag > 255);
      bits |= flag << lane;
    }
    return bits;
  }
  function load(address: number, count: number) {
    if (address + count > memory.size) throw new RangeError('Load exceeds the admitted memory.');
    let value = 0;
    for (let lane = 0; lane < count; lane++) value |= memory.read(address + lane) << (lane * 8);
    return value;
  }

  while (head + input.length + 6 < trace.length && pc >= 0 && pc < code.length) {
    const op = code[pc];
    const imm = operands[pc];
    pc++;
    instructions++;
    switch (op) {
      case Op.Input:
        for (const [offset, byte] of input.entries()) {
          memory.commit(imm + offset, byte);
          trace[head++] = inputId[byte];
        }
        trace[head++] = unchanged;
        break;
      case Op.Halt:
        trace[head++] = halt;
        return { trace: trace.subarray(0, head), ms: performance.now() - start, instructions, commits: memory.commits };
      case Op.Const: case Op.Get: case Op.GlobalGet: {
        const value = op === Op.Const ? imm : saved.read(frame.base + imm, frame.priorCommits);
        stack.commit(depth++, value);
        word(value, 4);
        trace[head++] = push;
        break;
      }
      case Op.Set: case Op.Tee: case Op.GlobalSet: {
        const value = stack.read(depth - 1);
        saved.commit(frame.base + imm, value);
        if (op !== Op.GlobalSet) word(value, 4);
        if (op !== Op.Tee) depth--;
        trace[head++] = op === Op.Tee ? unchanged : discard;
        break;
      }
      case Op.Drop: depth--; trace[head++] = discard; break;
      case Op.Select: {
        const condition = stack.read(--depth);
        const otherwise = stack.read(--depth);
        const value = condition ? stack.read(depth - 1) : otherwise;
        stack.commit(depth - 1, value);
        word(value, 4);
        trace[head++] = choice;
        break;
      }
      case Op.Add: case Op.Sub: case Op.Eq: case Op.Ne: case Op.LtS: case Op.LtU: case Op.GtS: case Op.GtU:
      case Op.LeS: case Op.LeU: case Op.GeS: case Op.GeU: {
        const b = stack.read(--depth);
        const a = stack.read(depth - 1);
        let value: number;
        let marks = 0;
        switch (op) {
          case Op.Add: value = a + b; marks = carries(a, b, false); break;
          case Op.Sub: value = a - b; marks = carries(a, b, true); break;
          case Op.Eq: value = Number(a === b); break;
          case Op.Ne: value = Number(a !== b); break;
          case Op.LtS: value = Number(a < b); break;
          case Op.LtU: value = Number((a >>> 0) < (b >>> 0)); break;
          case Op.GtS: value = Number(a > b); break;
          case Op.GtU: value = Number((a >>> 0) > (b >>> 0)); break;
          case Op.LeS: value = Number(a <= b); break;
          case Op.LeU: value = Number((a >>> 0) <= (b >>> 0)); break;
          case Op.GeS: value = Number(a >= b); break;
          case Op.GeU: value = Number((a >>> 0) >= (b >>> 0)); break;
          default: throw new Error('Missing arithmetic gate.');
        }
        stack.commit(depth - 1, value);
        word(value, 4, marks);
        trace[head++] = pair;
        break;
      }
      case Op.Eqz: {
        const value = Number(stack.read(depth - 1) === 0);
        stack.commit(depth - 1, value);
        word(value, 4);
        trace[head++] = replace;
        break;
      }
      case Op.Load: case Op.Load8U: case Op.Load8S: case Op.Load16U: case Op.Load16S: {
        const address = (stack.read(depth - 1) + imm) >>> 0;
        const lanes = op === Op.Load ? 4 : op === Op.Load8U || op === Op.Load8S ? 1 : 2;
        let value = load(address, lanes);
        let marks = 0;
        if (op === Op.Load8S && value >= 128) { value -= 256; marks = 15; }
        if (op === Op.Load16S && value >= 32768) { value -= 65536; marks = 14; }
        stack.commit(depth - 1, value);
        word(value, 4, marks);
        trace[head++] = replace;
        break;
      }
      case Op.Store: case Op.Store8: case Op.Store16: {
        const value = stack.read(--depth);
        const address = (stack.read(--depth) + imm) >>> 0;
        const lanes = op === Op.Store ? 4 : op === Op.Store8 ? 1 : 2;
        for (let lane = 0; lane < lanes; lane++) memory.commit(address + lane, (value >>> (lane * 8)) & 255);
        word(value, lanes);
        trace[head++] = store;
        break;
      }
      case Op.Branch: case Op.BranchIf:
        if (op === Op.BranchIf && stack.read(--depth) === 0) { trace[head++] = discard; break; }
        trace[head++] = branch;
        word(imm, 4);
        trace[head++] = op === Op.Branch ? jump : conditionalJump;
        pc += imm | 0;
        break;
      case Op.Call:
        frame = { parent: frame, base: frame.base + 256, priorCommits: saved.commits, next: pc, callOffset: imm };
        if (frame.base >= saved.size) throw new RangeError('Call exceeds the admitted depth.');
        trace[head++] = branch;
        word(imm, 4);
        trace[head++] = call;
        pc += imm | 0;
        break;
      case Op.Return:
        if (!frame.parent) throw new Error('Return without a call frame.');
        trace[head++] = branch;
        word(frame.next - pc, 4, carries(imm, frame.callOffset, true));
        trace[head++] = ret;
        pc = frame.next;
        frame = frame.parent;
        break;
      case Op.Output: trace[head++] = outputId[stack.read(--depth) & 255]; break;
      default: throw new Error(`Missing transition for opcode ${op}.`);
    }
    if (depth < 0 || depth > stack.size) throw new RangeError('Stack exceeded the admitted profile.');
  }
  throw new Error('Execution did not reach a halt inside the admitted program and trace.');
}

function compare(actual: Uint16Array, expected: Uint16Array) {
  for (let at = 0; at < Math.min(actual.length, expected.length); at++) {
    if (actual[at] !== expected[at]) {
      throw new Error(`Trace differs at token ${at}: produced ${names[actual[at]]}, expected ${names[expected[at]]}.`);
    }
  }
  if (actual.length !== expected.length) throw new Error(`Trace lengths differ: ${actual.length} versus ${expected.length}.`);
}

const { values, positionals } = parseArgs({ allowPositionals: true, options: { rounds: { type: 'string', default: '5' } } });
const [prefixPath, referencePath] = positionals;
const rounds = Number(values.rounds);
if (positionals.length !== 2 || !Number.isInteger(rounds) || rounds < 1) {
  throw new Error('Usage: node --experimental-transform-types benchmark_causal_sudoku.mts PROGRAM.txt REFERENCE.txt [--rounds=5]');
}
const prefixBytes = readFileSync(prefixPath);
const prefix = prefixBytes.toString('utf8').trim().split(/\s+/);
const referenceBytes = readFileSync(referencePath);
const expected = Uint16Array.from(referenceBytes.toString('utf8').trim().split(/\s+/), (name) => token(name === '<sp>' ? ' ' : name));
compare(run(prefix, 'direct').trace, expected);
compare(run(prefix, 'map').trace, expected);
const samples: { direct: number; map: number }[] = [];
let result = run(prefix, 'direct');
for (let round = 0; round < rounds; round++) {
  const first = round % 2 ? 'direct' : 'map';
  const second = first === 'direct' ? 'map' : 'direct';
  const a = run(prefix, first);
  const b = run(prefix, second);
  compare(a.trace, expected);
  compare(b.trace, expected);
  result = first === 'direct' ? a : b;
  samples.push({ direct: result.ms, map: first === 'map' ? a.ms : b.ms });
}
console.log(JSON.stringify({
  node: process.version, prefixSha256: createHash('sha256').update(prefixBytes).digest('hex'),
  referenceSha256: createHash('sha256').update(referenceBytes).digest('hex'),
  fullReferenceTokens: expected.length, generatedTokens: expected.length - prefix.length,
  instructions: result.instructions, memoryCommits: result.commits, samples,
}, null, 2));
