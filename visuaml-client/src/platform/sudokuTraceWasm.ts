// The Sudoku evidence module has one defined function and no imports or calls.
// We insert one observer import. All original instructions and branch depths
// stay in order. A single function export moves from index zero to index one.
const instructions: Record<number, string> = {
  0x02: 'block', 0x03: 'loop', 0x04: 'if', 0x05: 'else', 0x0b: 'end',
  0x0c: 'br', 0x0d: 'br_if', 0x0f: 'return', 0x20: 'local.get', 0x21: 'local.set',
  0x28: 'i32.load', 0x36: 'i32.store', 0x41: 'i32.const', 0x45: 'i32.eqz',
  0x48: 'i32.lt_s', 0x4a: 'i32.gt_s', 0x6a: 'i32.add', 0x6b: 'i32.sub', 0x6c: 'i32.mul',
};

function unsigned(value: number) {
  const bytes = [];
  do {
    const rest = value >>> 7;
    bytes.push((value & 127) | (rest ? 128 : 0));
    value = rest;
  } while (value);
  return bytes;
}

function signed(value: number) {
  const bytes = [];
  while (true) {
    const bits = value & 127;
    value >>= 7;
    const done = (value === 0 && !(bits & 64)) || (value === -1 && Boolean(bits & 64));
    bytes.push(bits | (done ? 0 : 128));
    if (done) return bytes;
  }
}

class Reader {
  offset = 0;
  constructor(readonly bytes: Uint8Array) {}

  byte() {
    if (this.offset >= this.bytes.length) throw new Error('Unexpected end of Sudoku WASM.');
    return this.bytes[this.offset++];
  }

  int(isSigned = false) {
    let value = 0;
    for (let shift = 0; shift < 35; shift += 7) {
      const byte = this.byte();
      value |= (byte & 127) << shift;
      if (!(byte & 128)) {
        return isSigned && shift < 28 && (byte & 64) ? value | (-1 << (shift + 7)) : value;
      }
    }
    throw new Error('Invalid immediate in Sudoku WASM.');
  }

  take(length: number) {
    if (length < 0 || this.offset + length > this.bytes.length) throw new Error('Invalid section length.');
    const start = this.offset;
    this.offset += length;
    return this.bytes.subarray(start, this.offset);
  }
}

export interface SudokuInstruction {
  opcode: string;
  operand?: number;
}

function readInstruction(reader: Reader) {
  const code = reader.byte();
  const opcode = instructions[code];
  if (!opcode) throw new Error(`Unexpected Sudoku opcode ${code.toString(16)}.`);
  let operand: number | undefined;
  if (code >= 2 && code <= 4) {
    if (reader.byte() !== 0x40) throw new Error('Expected an empty Sudoku block type.');
  } else if (code === 0x28 || code === 0x36) {
    reader.int(); // Alignment does not affect the effective address.
    operand = reader.int();
  } else if (code === 0x41 || code === 0x20 || code === 0x21 || code === 0x0c || code === 0x0d) {
    operand = reader.int(code === 0x41);
  }
  return { code, opcode, operand };
}

function readLocals(reader: Reader) {
  const groups = reader.int();
  let count = 1; // The first local is the argument to run.
  for (let i = 0; i < groups; i++) {
    count += reader.int();
    if (reader.byte() !== 0x7f) throw new Error('Expected i32 Sudoku locals.');
  }
  return count;
}

function readBody(section: Uint8Array) {
  const reader = new Reader(section);
  if (reader.int() !== 1) throw new Error('Expected exactly one Sudoku function.');
  const body = reader.take(reader.int());
  if (reader.offset !== section.length) throw new Error('Unexpected bytes after Sudoku function.');
  return body;
}

export function decodeSudoku(source: Uint8Array<ArrayBuffer>) {
  if (!WebAssembly.validate(source)) throw new Error('Invalid Sudoku WebAssembly.');
  const module = new Reader(source);
  module.take(8);
  for (const kind of [1, 3, 5, 7]) {
    if (module.byte() !== kind) throw new Error('Unexpected Sudoku WASM layout.');
    module.take(module.int());
  }
  if (module.byte() !== 10) throw new Error('Expected the Sudoku code section.');
  const body = readBody(module.take(module.int()));
  if (module.offset !== source.length) throw new Error('Unexpected bytes in Sudoku module.');
  const reader = new Reader(body);
  const locals = readLocals(reader);
  if (locals !== 5) throw new Error('Unexpected Sudoku local slots.');
  const program = [];
  while (reader.offset < body.length) program.push(readInstruction(reader));
  return { program, locals };
}

function probe(id: number) {
  return [0x41, ...signed(id), 0x10, 0];
}

function boardProbe(placement: boolean) {
  // local 2 holds the board byte address. The negative ranges distinguish
  // clearing a cell from filling one without another observer signature.
  return [0x41, ...signed(placement ? -325 : -1), 0x20, 2, 0x6b, 0x10, 0];
}

function instrumentBody(data: Uint8Array) {
  const reader = new Reader(data);
  readLocals(reader);
  const body = [...data.subarray(0, reader.offset)];
  const trace: SudokuInstruction[] = [];
  const original: SudokuInstruction[] = [];
  let boardSites = 0;
  while (reader.offset < data.length) {
    const start = reader.offset;
    const { code, opcode, operand } = readInstruction(reader);
    const instruction = { opcode, operand };
    // else and end delimit control blocks. Count the executable opcode visits.
    if (code !== 0x05 && code !== 0x0b) {
      body.push(...probe(trace.length));
      trace.push(instruction);
    }
    body.push(...data.subarray(start, reader.offset));
    const address = original[original.length - 2];
    const value = original[original.length - 1];
    if (code === 0x36 && operand === 0 && address?.opcode === 'local.get' && address.operand === 2) {
      if (value?.opcode === 'i32.const' && value.operand === 0) {
        body.push(...boardProbe(false));
        boardSites++;
      } else if (value?.opcode === 'local.get' && value.operand === 3) {
        body.push(...boardProbe(true));
        boardSites++;
      }
    }
    original.push(instruction);
  }
  if (boardSites !== 2) throw new Error('Could not find the two archived Sudoku board stores.');
  return { body, trace };
}

const encode = (value: string) => [...new TextEncoder().encode(value)];
const name = (value: string) => [value.length, ...encode(value)];
const section = (kind: number, body: number[]) => [kind, ...unsigned(body.length), ...body];

export function instrumentSudoku(source: Uint8Array) {
  const module = new Reader(source);
  const output = [...module.take(8)];
  let trace: SudokuInstruction[] | undefined;
  const expectedSections = [1, 3, 5, 7, 10];
  for (const kind of expectedSections) {
    if (module.byte() !== kind) throw new Error('Unexpected Sudoku WASM layout.');
    const bytes = module.take(module.int());
    if (kind === 1) {
      if (bytes.join(',') !== '1,96,1,127,1,127') throw new Error('Unexpected Sudoku function type.');
      output.push(...section(kind, [2, ...bytes.subarray(1), 0x60, 1, 0x7f, 0]));
      output.push(...section(2, [1, ...name('trace'), ...name('visit'), 0, 1]));
    } else if (kind === 7) {
      if (bytes.join(',') !== [2, ...name('run'), 0, 0, ...name('memory'), 2, 0].join(',')) {
        throw new Error('Unexpected Sudoku exports.');
      }
      output.push(...section(kind, [2, ...name('run'), 0, 1, ...name('memory'), 2, 0]));
    } else if (kind === 10) {
      const instrumented = instrumentBody(readBody(bytes));
      trace = instrumented.trace;
      output.push(...section(kind, [1, ...unsigned(instrumented.body.length), ...instrumented.body]));
    } else {
      output.push(...section(kind, [...bytes]));
    }
  }
  if (!trace || module.offset !== source.length) throw new Error('Unexpected bytes in Sudoku module.');
  return { bytes: Uint8Array.from(output), trace };
}
