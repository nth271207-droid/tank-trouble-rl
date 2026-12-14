"""Deterministic thin-wall maze generator and all-pairs BFS shortest-path solver."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


# Fixed neighbor traversal order: UP, RIGHT, DOWN, LEFT
NEIGHBOR_DIRS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)


class Mulberry32:
    """Bit-exact 32-bit Mulberry32 PRNG matching TypeScript Math.imul / >>> 0 behavior."""

    def __init__(self, seed: int) -> None:
        self.state: int = int(seed) & 0xFFFFFFFF

    def next_uint32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ ((t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return (t ^ (t >> 14)) & 0xFFFFFFFF

    def next_float(self) -> float:
        """Return a deterministic float in [0.0, 1.0)."""
        return self.next_uint32() / 4294967296.0

    def next_int(self, max_exclusive: int) -> int:
        """Return a deterministic integer in [0, max_exclusive)."""
        if max_exclusive <= 0:
            raise ValueError(f"max_exclusive must be positive, got {max_exclusive}")
        return int(self.next_float() * max_exclusive)

    def shuffle_in_place(self, items: list[Any]) -> None:
        """Deterministic Fisher-Yates shuffle."""
        for i in range(len(items) - 1, 0, -1):
            j = self.next_int(i + 1)
            items[i], items[j] = items[j], items[i]


@dataclass
class Maze:
    """Grid maze with thin walls, merged collision segments, and precomputed BFS tables."""

    cols: int
    rows: int
    cell_size: float
    seed: int
    wall_removal_ratio: float
    h_walls: np.ndarray  # shape (rows + 1, cols), bool
    v_walls: np.ndarray  # shape (rows, cols + 1), bool
    segments: np.ndarray  # shape (N, 4), float64: [x1, y1, x2, y2]
    dist_table: np.ndarray  # shape (rows * cols, rows * cols), int32
    next_cell_table: np.ndarray  # shape (rows * cols, rows * cols), int32

    @property
    def width(self) -> float:
        return self.cols * self.cell_size

    @property
    def height(self) -> float:
        return self.rows * self.cell_size

    @property
    def num_cells(self) -> int:
        return self.rows * self.cols

    @classmethod
    def from_config(cls, config: dict[str, Any], seed: int) -> Maze:
        maze_cfg = config["maze"]
        return generate_maze(
            cols=int(maze_cfg["cols"]),
            rows=int(maze_cfg["rows"]),
            cell_size=float(maze_cfg["cell_size"]),
            seed=int(seed),
            wall_removal_ratio=float(maze_cfg.get("wall_removal_ratio", 0.25)),
        )

    def cell_index(self, r: int, c: int) -> int:
        return r * self.cols + c

    def index_to_rc(self, idx: int) -> tuple[int, int]:
        return divmod(idx, self.cols)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        c = int(math.floor(x / self.cell_size))
        r = int(math.floor(y / self.cell_size))
        c = max(0, min(self.cols - 1, c))
        r = max(0, min(self.rows - 1, r))
        return r, c

    def cell_center(self, r: int, c: int) -> tuple[float, float]:
        return ((c + 0.5) * self.cell_size, (r + 0.5) * self.cell_size)

    def can_move(self, r: int, c: int, dr: int, dc: int) -> bool:
        """Check whether moving from cell (r, c) by (dr, dc) is unobstructed."""
        nr = r + dr
        nc = c + dc
        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            return False
        if dr == -1 and dc == 0:
            return not bool(self.h_walls[r, c])
        if dr == 1 and dc == 0:
            return not bool(self.h_walls[r + 1, c])
        if dr == 0 and dc == -1:
            return not bool(self.v_walls[r, c])
        if dr == 0 and dc == 1:
            return not bool(self.v_walls[r, c + 1])
        return False

    def is_connected(self) -> bool:
        """Verify all cells are mutually reachable from cell (0, 0)."""
        if self.num_cells == 0:
            return True
        return bool(np.all(self.dist_table[0] >= 0))

    def get_shortest_path(
        self, src_rc: tuple[int, int], dst_rc: tuple[int, int]
    ) -> list[tuple[int, int]]:
        """Return cell coordinate list from src_rc to dst_rc (inclusive)."""
        src_idx = self.cell_index(src_rc[0], src_rc[1])
        dst_idx = self.cell_index(dst_rc[0], dst_rc[1])
        if self.dist_table[src_idx, dst_idx] < 0:
            return []
        path = [src_rc]
        curr = src_idx
        while curr != dst_idx:
            curr = int(self.next_cell_table[curr, dst_idx])
            if curr < 0:
                return []
            path.append(self.index_to_rc(curr))
        return path

    def get_bfs_direction(
        self, from_x: float, from_y: float, to_x: float, to_y: float
    ) -> tuple[float, float, int]:
        """Return unit world direction (dx, dy) along shortest BFS path and cell distance."""
        sr, sc = self.world_to_cell(from_x, from_y)
        tr, tc = self.world_to_cell(to_x, to_y)
        src_idx = self.cell_index(sr, sc)
        dst_idx = self.cell_index(tr, tc)
        cell_dist = int(self.dist_table[src_idx, dst_idx])

        if src_idx == dst_idx or cell_dist < 0:
            vx = to_x - from_x
            vy = to_y - from_y
        else:
            next_idx = int(self.next_cell_table[src_idx, dst_idx])
            nr, nc = self.index_to_rc(next_idx)
            tx, ty = self.cell_center(nr, nc)
            vx = tx - from_x
            vy = ty - from_y

        norm = math.hypot(vx, vy)
        if norm <= 1e-9:
            return 0.0, 0.0, cell_dist
        return vx / norm, vy / norm, cell_dist


def _merge_wall_segments(
    h_walls: np.ndarray, v_walls: np.ndarray, cols: int, rows: int, cell_size: float
) -> np.ndarray:
    """Merge adjacent collinear walls into minimal line segments [x1, y1, x2, y2]."""
    segs: list[tuple[float, float, float, float]] = []

    for r in range(rows + 1):
        y = float(r * cell_size)
        c = 0
        while c < cols:
            if h_walls[r, c]:
                c_start = c
                while c < cols and h_walls[r, c]:
                    c += 1
                segs.append((float(c_start * cell_size), y, float(c * cell_size), y))
            else:
                c += 1

    for c in range(cols + 1):
        x = float(c * cell_size)
        r = 0
        while r < rows:
            if v_walls[r, c]:
                r_start = r
                while r < rows and v_walls[r, c]:
                    r += 1
                segs.append((x, float(r_start * cell_size), x, float(r * cell_size)))
            else:
                r += 1

    if not segs:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(segs, dtype=np.float64)


def _compute_all_pairs_bfs(
    h_walls: np.ndarray, v_walls: np.ndarray, cols: int, rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute all-pairs BFS distance and first-hop tables."""
    num_cells = rows * cols
    dist_table = np.full((num_cells, num_cells), -1, dtype=np.int32)
    next_cell_table = np.full((num_cells, num_cells), -1, dtype=np.int32)

    for src in range(num_cells):
        dist_table[src, src] = 0
        next_cell_table[src, src] = src
        queue: deque[int] = deque([src])

        while queue:
            curr = queue.popleft()
            r, c = divmod(curr, cols)
            curr_dist = int(dist_table[src, curr])

            for dr, dc in NEIGHBOR_DIRS:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                    continue
                if dr == -1 and h_walls[r, c]:
                    continue
                if dr == 1 and h_walls[r + 1, c]:
                    continue
                if dc == -1 and v_walls[r, c]:
                    continue
                if dc == 1 and v_walls[r, c + 1]:
                    continue

                nxt = nr * cols + nc
                if dist_table[src, nxt] == -1:
                    dist_table[src, nxt] = curr_dist + 1
                    next_cell_table[src, nxt] = nxt if curr == src else next_cell_table[src, curr]
                    queue.append(nxt)

    return dist_table, next_cell_table


def generate_maze(
    cols: int,
    rows: int,
    cell_size: float,
    seed: int,
    wall_removal_ratio: float = 0.25,
) -> Maze:
    """Generate a deterministic thin-wall maze via Randomized DFS + loop creation."""
    if cols <= 0 or rows <= 0:
        raise ValueError(f"Maze dimensions must be positive, got {cols}x{rows}")

    rng = Mulberry32(seed)
    h_walls = np.ones((rows + 1, cols), dtype=bool)
    v_walls = np.ones((rows, cols + 1), dtype=bool)
    visited = np.zeros((rows, cols), dtype=bool)

    start_r = rng.next_int(rows)
    start_c = rng.next_int(cols)
    visited[start_r, start_c] = True
    stack: list[tuple[int, int]] = [(start_r, start_c)]

    while stack:
        r, c = stack[-1]
        unvisited: list[tuple[int, int, int, int]] = []
        for dr, dc in NEIGHBOR_DIRS:
            nr = r + dr
            nc = c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                unvisited.append((nr, nc, dr, dc))

        if not unvisited:
            stack.pop()
            continue

        choice = unvisited[rng.next_int(len(unvisited))]
        nr, nc, dr, dc = choice
        if dr == -1:
            h_walls[r, c] = False
        elif dr == 1:
            h_walls[r + 1, c] = False
        elif dc == -1:
            v_walls[r, c] = False
        elif dc == 1:
            v_walls[r, c + 1] = False

        visited[nr, nc] = True
        stack.append((nr, nc))

    # Remove a fraction of remaining interior walls to introduce loops for dodging
    if wall_removal_ratio > 0.0:
        candidates: list[tuple[int, int, int]] = []
        # 0 = horizontal, 1 = vertical; fixed order for 100% TS parity
        for r in range(1, rows):
            for c in range(cols):
                if h_walls[r, c]:
                    candidates.append((0, r, c))
        for r in range(rows):
            for c in range(1, cols):
                if v_walls[r, c]:
                    candidates.append((1, r, c))

        if candidates:
            num_remove = int(len(candidates) * wall_removal_ratio + 0.5)
            num_remove = max(0, min(len(candidates), num_remove))
            rng.shuffle_in_place(candidates)
            for wall_type, wr, wc in candidates[:num_remove]:
                if wall_type == 0:
                    h_walls[wr, wc] = False
                else:
                    v_walls[wr, wc] = False

    segments = _merge_wall_segments(h_walls, v_walls, cols, rows, cell_size)
    dist_table, next_cell_table = _compute_all_pairs_bfs(h_walls, v_walls, cols, rows)

    return Maze(
        cols=cols,
        rows=rows,
        cell_size=float(cell_size),
        seed=int(seed),
        wall_removal_ratio=float(wall_removal_ratio),
        h_walls=h_walls,
        v_walls=v_walls,
        segments=segments,
        dist_table=dist_table,
        next_cell_table=next_cell_table,
    )


def build_maze_from_walls(
    cols: int,
    rows: int,
    cell_size: float,
    h_walls: Sequence[Sequence[bool]] | np.ndarray,
    v_walls: Sequence[Sequence[bool]] | np.ndarray,
    seed: int = 0,
) -> Maze:
    """Construct a Maze directly from explicit wall grids (useful for unit tests)."""
    h_arr = np.asarray(h_walls, dtype=bool).copy()
    v_arr = np.asarray(v_walls, dtype=bool).copy()
    if h_arr.shape != (rows + 1, cols):
        raise ValueError(f"Expected h_walls shape {(rows + 1, cols)}, got {h_arr.shape}")
    if v_arr.shape != (rows, cols + 1):
        raise ValueError(f"Expected v_walls shape {(rows, cols + 1)}, got {v_arr.shape}")
    segments = _merge_wall_segments(h_arr, v_arr, cols, rows, cell_size)
    dist_table, next_cell_table = _compute_all_pairs_bfs(h_arr, v_arr, cols, rows)
    return Maze(
        cols=cols,
        rows=rows,
        cell_size=float(cell_size),
        seed=int(seed),
        wall_removal_ratio=0.0,
        h_walls=h_arr,
        v_walls=v_arr,
        segments=segments,
        dist_table=dist_table,
        next_cell_table=next_cell_table,
    )
