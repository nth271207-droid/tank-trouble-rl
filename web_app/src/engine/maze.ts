import { GAME_CONFIG, type GameConfig } from './config';

// Fixed neighbor traversal order: UP, RIGHT, DOWN, LEFT (100% parity with Python)
export const NEIGHBOR_DIRS: ReadonlyArray<readonly [number, number]> = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1],
];

export type WallSegment = readonly [number, number, number, number];

export class Mulberry32 {
  public state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  nextUint32(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
    t = (t ^ ((t + (Math.imul(t ^ (t >>> 7), t | 61) >>> 0)) >>> 0)) >>> 0;
    return (t ^ (t >>> 14)) >>> 0;
  }

  nextFloat(): number {
    return this.nextUint32() / 4294967296.0;
  }

  nextInt(maxExclusive: number): number {
    if (maxExclusive <= 0) {
      throw new Error(`maxExclusive must be positive, got ${maxExclusive}`);
    }
    return Math.floor(this.nextFloat() * maxExclusive);
  }

  shuffleInPlace<T>(items: T[]): void {
    for (let i = items.length - 1; i > 0; i--) {
      const j = this.nextInt(i + 1);
      const tmp = items[i];
      items[i] = items[j];
      items[j] = tmp;
    }
  }
}

export class Maze {
  public readonly cols: number;
  public readonly rows: number;
  public readonly cellSize: number;
  public readonly seed: number;
  public readonly wallRemovalRatio: number;
  public readonly hWalls: Uint8Array; // (rows + 1) * cols
  public readonly vWalls: Uint8Array; // rows * (cols + 1)
  public readonly segments: WallSegment[];
  public readonly distTable: Int32Array; // (rows * cols)^2
  public readonly nextCellTable: Int32Array; // (rows * cols)^2

  constructor(params: {
    cols: number;
    rows: number;
    cellSize: number;
    seed: number;
    wallRemovalRatio: number;
    hWalls: Uint8Array;
    vWalls: Uint8Array;
    segments: WallSegment[];
    distTable: Int32Array;
    nextCellTable: Int32Array;
  }) {
    this.cols = params.cols;
    this.rows = params.rows;
    this.cellSize = params.cellSize;
    this.seed = params.seed;
    this.wallRemovalRatio = params.wallRemovalRatio;
    this.hWalls = params.hWalls;
    this.vWalls = params.vWalls;
    this.segments = params.segments;
    this.distTable = params.distTable;
    this.nextCellTable = params.nextCellTable;
  }

  get width(): number {
    return this.cols * this.cellSize;
  }

  get height(): number {
    return this.rows * this.cellSize;
  }

  get numCells(): number {
    return this.rows * this.cols;
  }

  static fromConfig(seed: number, config: GameConfig = GAME_CONFIG): Maze {
    return generateMaze(
      config.maze.cols,
      config.maze.rows,
      config.maze.cell_size,
      seed,
      config.maze.wall_removal_ratio,
    );
  }

  hasHWall(r: number, c: number): boolean {
    return this.hWalls[r * this.cols + c] !== 0;
  }

  hasVWall(r: number, c: number): boolean {
    return this.vWalls[r * (this.cols + 1) + c] !== 0;
  }

  cellIndex(r: number, c: number): number {
    return r * this.cols + c;
  }

  indexToRc(idx: number): [number, number] {
    return [Math.floor(idx / this.cols), idx % this.cols];
  }

  worldToCell(x: number, y: number): [number, number] {
    let c = Math.floor(x / this.cellSize);
    let r = Math.floor(y / this.cellSize);
    c = Math.max(0, Math.min(this.cols - 1, c));
    r = Math.max(0, Math.min(this.rows - 1, r));
    return [r, c];
  }

  cellCenter(r: number, c: number): [number, number] {
    return [(c + 0.5) * this.cellSize, (r + 0.5) * this.cellSize];
  }

  canMove(r: number, c: number, dr: number, dc: number): boolean {
    const nr = r + dr;
    const nc = c + dc;
    if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) {
      return false;
    }
    if (dr === -1 && dc === 0) return !this.hasHWall(r, c);
    if (dr === 1 && dc === 0) return !this.hasHWall(r + 1, c);
    if (dr === 0 && dc === -1) return !this.hasVWall(r, c);
    if (dr === 0 && dc === 1) return !this.hasVWall(r, c + 1);
    return false;
  }

  getDist(srcIdx: number, dstIdx: number): number {
    return this.distTable[srcIdx * this.numCells + dstIdx];
  }

  getNextCell(srcIdx: number, dstIdx: number): number {
    return this.nextCellTable[srcIdx * this.numCells + dstIdx];
  }

  getBfsDirection(fromX: number, fromY: number, toX: number, toY: number): [number, number, number] {
    const [sr, sc] = this.worldToCell(fromX, fromY);
    const [tr, tc] = this.worldToCell(toX, toY);
    const srcIdx = this.cellIndex(sr, sc);
    const dstIdx = this.cellIndex(tr, tc);
    const cellDist = this.getDist(srcIdx, dstIdx);

    let vx: number;
    let vy: number;
    if (srcIdx === dstIdx || cellDist < 0) {
      vx = toX - fromX;
      vy = toY - fromY;
    } else {
      const nextIdx = this.getNextCell(srcIdx, dstIdx);
      const [nr, nc] = this.indexToRc(nextIdx);
      const [tx, ty] = this.cellCenter(nr, nc);
      vx = tx - fromX;
      vy = ty - fromY;
    }

    const norm = Math.hypot(vx, vy);
    if (norm <= 1e-9) {
      return [0.0, 0.0, cellDist];
    }
    return [vx / norm, vy / norm, cellDist];
  }
}

function mergeWallSegments(
  hWalls: Uint8Array,
  vWalls: Uint8Array,
  cols: number,
  rows: number,
  cellSize: number,
): WallSegment[] {
  const segs: WallSegment[] = [];

  for (let r = 0; r <= rows; r++) {
    const y = r * cellSize;
    let c = 0;
    while (c < cols) {
      if (hWalls[r * cols + c] !== 0) {
        const cStart = c;
        while (c < cols && hWalls[r * cols + c] !== 0) {
          c++;
        }
        segs.push([cStart * cellSize, y, c * cellSize, y]);
      } else {
        c++;
      }
    }
  }

  for (let c = 0; c <= cols; c++) {
    const x = c * cellSize;
    let r = 0;
    while (r < rows) {
      if (vWalls[r * (cols + 1) + c] !== 0) {
        const rStart = r;
        while (r < rows && vWalls[r * (cols + 1) + c] !== 0) {
          r++;
        }
        segs.push([x, rStart * cellSize, x, r * cellSize]);
      } else {
        r++;
      }
    }
  }

  return segs;
}

function computeAllPairsBfs(
  hWalls: Uint8Array,
  vWalls: Uint8Array,
  cols: number,
  rows: number,
): { distTable: Int32Array; nextCellTable: Int32Array } {
  const numCells = rows * cols;
  const distTable = new Int32Array(numCells * numCells).fill(-1);
  const nextCellTable = new Int32Array(numCells * numCells).fill(-1);
  const queue = new Int32Array(numCells);

  for (let src = 0; src < numCells; src++) {
    const rowOff = src * numCells;
    distTable[rowOff + src] = 0;
    nextCellTable[rowOff + src] = src;

    let head = 0;
    let tail = 0;
    queue[tail++] = src;

    while (head < tail) {
      const curr = queue[head++];
      const r = Math.floor(curr / cols);
      const c = curr % cols;
      const currDist = distTable[rowOff + curr];

      for (let d = 0; d < 4; d++) {
        const dr = NEIGHBOR_DIRS[d][0];
        const dc = NEIGHBOR_DIRS[d][1];
        const nr = r + dr;
        const nc = c + dc;
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
          continue;
        }
        if (dr === -1 && hWalls[r * cols + c] !== 0) continue;
        if (dr === 1 && hWalls[(r + 1) * cols + c] !== 0) continue;
        if (dc === -1 && vWalls[r * (cols + 1) + c] !== 0) continue;
        if (dc === 1 && vWalls[r * (cols + 1) + c + 1] !== 0) continue;

        const nxt = nr * cols + nc;
        if (distTable[rowOff + nxt] === -1) {
          distTable[rowOff + nxt] = currDist + 1;
          nextCellTable[rowOff + nxt] = curr === src ? nxt : nextCellTable[rowOff + curr];
          queue[tail++] = nxt;
        }
      }
    }
  }

  return { distTable, nextCellTable };
}

export function generateMaze(
  cols: number,
  rows: number,
  cellSize: number,
  seed: number,
  wallRemovalRatio: number = 0.25,
): Maze {
  if (cols <= 0 || rows <= 0) {
    throw new Error(`Maze dimensions must be positive, got ${cols}x${rows}`);
  }

  const rng = new Mulberry32(seed);
  const hWalls = new Uint8Array((rows + 1) * cols).fill(1);
  const vWalls = new Uint8Array(rows * (cols + 1)).fill(1);
  const visited = new Uint8Array(rows * cols);

  const startR = rng.nextInt(rows);
  const startC = rng.nextInt(cols);
  visited[startR * cols + startC] = 1;
  const stack: Array<[number, number]> = [[startR, startC]];

  while (stack.length > 0) {
    const [r, c] = stack[stack.length - 1];
    const unvisited: Array<[number, number, number, number]> = [];
    for (let d = 0; d < 4; d++) {
      const dr = NEIGHBOR_DIRS[d][0];
      const dc = NEIGHBOR_DIRS[d][1];
      const nr = r + dr;
      const nc = c + dc;
      if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && visited[nr * cols + nc] === 0) {
        unvisited.push([nr, nc, dr, dc]);
      }
    }

    if (unvisited.length === 0) {
      stack.pop();
      continue;
    }

    const [nr, nc, dr, dc] = unvisited[rng.nextInt(unvisited.length)];
    if (dr === -1) {
      hWalls[r * cols + c] = 0;
    } else if (dr === 1) {
      hWalls[(r + 1) * cols + c] = 0;
    } else if (dc === -1) {
      vWalls[r * (cols + 1) + c] = 0;
    } else if (dc === 1) {
      vWalls[r * (cols + 1) + c + 1] = 0;
    }

    visited[nr * cols + nc] = 1;
    stack.push([nr, nc]);
  }

  if (wallRemovalRatio > 0.0) {
    const candidates: Array<[number, number, number]> = [];
    for (let r = 1; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (hWalls[r * cols + c] !== 0) {
          candidates.push([0, r, c]);
        }
      }
    }
    for (let r = 0; r < rows; r++) {
      for (let c = 1; c < cols; c++) {
        if (vWalls[r * (cols + 1) + c] !== 0) {
          candidates.push([1, r, c]);
        }
      }
    }

    if (candidates.length > 0) {
      let numRemove = Math.floor(candidates.length * wallRemovalRatio + 0.5);
      numRemove = Math.max(0, Math.min(candidates.length, numRemove));
      rng.shuffleInPlace(candidates);
      for (let i = 0; i < numRemove; i++) {
        const [wallType, wr, wc] = candidates[i];
        if (wallType === 0) {
          hWalls[wr * cols + wc] = 0;
        } else {
          vWalls[wr * (cols + 1) + wc] = 0;
        }
      }
    }
  }

  const segments = mergeWallSegments(hWalls, vWalls, cols, rows, cellSize);
  const { distTable, nextCellTable } = computeAllPairsBfs(hWalls, vWalls, cols, rows);

  return new Maze({
    cols,
    rows,
    cellSize,
    seed: Math.trunc(seed),
    wallRemovalRatio,
    hWalls,
    vWalls,
    segments,
    distTable,
    nextCellTable,
  });
}

export function selectSpawnCells(
  maze: Maze,
  rng: Mulberry32,
  minSpawnBfsDist: number = 2,
): [[number, number], [number, number]] {
  const nCells = maze.numCells;
  if (nCells <= 1) {
    return [
      [0, 0],
      [0, 0],
    ];
  }
  const idx0 = rng.nextInt(nCells);
  const candidates: number[] = [];
  for (let idx = 0; idx < nCells; idx++) {
    if (idx !== idx0 && maze.getDist(idx0, idx) >= minSpawnBfsDist) {
      candidates.push(idx);
    }
  }
  let idx1: number;
  if (candidates.length > 0) {
    idx1 = candidates[rng.nextInt(candidates.length)];
  } else {
    idx1 = 0;
    let bestDist = -2;
    for (let idx = 0; idx < nCells; idx++) {
      const d = maze.getDist(idx0, idx);
      if (d > bestDist) {
        bestDist = d;
        idx1 = idx;
      }
    }
  }
  return [maze.indexToRc(idx0), maze.indexToRc(idx1)];
}
