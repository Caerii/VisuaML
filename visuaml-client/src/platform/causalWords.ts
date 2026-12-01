const chunkBits = 16;
const chunkSize = 1 << chunkBits;
const chunkMask = chunkSize - 1;
const pageBits = 12;
const pageSize = 1 << pageBits;
const pageMask = pageSize - 1;

export type HistoryIndex = 'direct' | 'map';

// Exact hard attention over (address, commit position) keys. Matching addresses
// outrank all others, then recency breaks ties. Position zero denotes the
// immutable prompt. The index stores positions, never the current values.
export class CausalWords {
  private readonly values: Int32Array[] = [];
  private readonly previous: Uint32Array[] = [];
  private readonly direct: Uint32Array | undefined;
  private readonly pages: (Uint32Array | undefined)[] | undefined;
  private readonly map: Map<number, number> | undefined;
  private readonly prompt: Int32Array | undefined;
  private length = 0;

  constructor(readonly size: number, index: HistoryIndex = 'direct', prompt?: Int32Array) {
    if (prompt && prompt.length > size) throw new RangeError('Prompt exceeds the admitted memory.');
    this.prompt = prompt?.slice();
    if (index === 'map') this.map = new Map();
    else if (size <= chunkSize) this.direct = new Uint32Array(size);
    else this.pages = new Array(Math.ceil(size / pageSize));
  }

  get commits() { return this.length; }

  winner(address: number) {
    if (this.direct) return this.direct[address];
    if (this.pages) return this.pages[address >>> pageBits]?.[address & pageMask] ?? 0;
    return this.map!.get(address) ?? 0;
  }

  read(address: number, after = -1) {
    const position = this.winner(address);
    if (position <= after) return 0;
    if (position === 0) return this.prompt?.[address] ?? 0;
    return this.values[position >>> chunkBits][position & chunkMask];
  }

  readAt(address: number, cutoff: number) {
    if (!Number.isInteger(cutoff) || cutoff < 0 || cutoff > this.length) throw new RangeError('Invalid causal cutoff.');
    let position = this.winner(address);
    while (position > cutoff) {
      position = this.previous[position >>> chunkBits][position & chunkMask];
    }
    return position ? this.values[position >>> chunkBits][position & chunkMask] : this.prompt?.[address] ?? 0;
  }

  commit(address: number, value: number) {
    if ((address >>> 0) !== address || address >= this.size || this.length === 0xffffffff) {
      throw new RangeError('Causal commit outside the admitted history.');
    }
    const previous = this.winner(address);
    const position = ++this.length;
    const chunk = position >>> chunkBits;
    if (!this.values[chunk]) {
      this.values[chunk] = new Int32Array(chunkSize);
      this.previous[chunk] = new Uint32Array(chunkSize);
    }
    this.values[chunk][position & chunkMask] = value;
    this.previous[chunk][position & chunkMask] = previous;
    if (this.direct) this.direct[address] = position;
    else if (this.pages) {
      const page = address >>> pageBits;
      (this.pages[page] ??= new Uint32Array(pageSize))[address & pageMask] = position;
    } else this.map!.set(address, position);
    return position;
  }

  snapshot(length = this.size) {
    return Array.from({ length }, (_, address) => this.read(address));
  }
}
