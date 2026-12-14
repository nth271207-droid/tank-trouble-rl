"""Comprehensive unit tests for maze generation, 2D physics, collisions, and bounce raycasts."""

from __future__ import annotations

from collections import deque
import math

import numpy as np
import pytest

from rl_training.engine.config import load_config
from rl_training.engine.maze import NEIGHBOR_DIRS, build_maze_from_walls, generate_maze
from rl_training.engine.physics import (
    PhysicsWorld,
    Tank,
    advance_bullet_step,
    cast_bounce_ray,
    resolve_circle_walls,
)


def _open_box_maze(cols: int = 1, rows: int = 1, cell_size: float = 100.0):
    """Create a maze with only outer boundary walls and no interior walls."""
    h_walls = np.zeros((rows + 1, cols), dtype=bool)
    v_walls = np.zeros((rows, cols + 1), dtype=bool)
    h_walls[0, :] = True
    h_walls[rows, :] = True
    v_walls[:, 0] = True
    v_walls[:, cols] = True
    return build_maze_from_walls(cols, rows, cell_size, h_walls, v_walls, seed=0)


def test_config_constants() -> None:
    cfg = load_config()
    assert cfg["maze"]["cols"] == 5
    assert cfg["maze"]["rows"] == 5
    assert cfg["maze"]["cell_size"] == pytest.approx(100.0)
    assert cfg["maze"]["wall_removal_ratio"] == pytest.approx(0.25)

    assert cfg["simulation"]["fps"] == 30
    assert cfg["simulation"]["dt"] == pytest.approx(1.0 / 30.0)

    assert cfg["tank"]["radius"] == pytest.approx(14.0)
    assert cfg["tank"]["max_bullets"] == 5

    assert cfg["bullet"]["lifetime"] == pytest.approx(7.5)
    assert cfg["bullet"]["self_immunity_time"] == pytest.approx(0.15)
    assert cfg["bullet"]["speed"] == pytest.approx(260.0)


def test_maze_always_connected_and_deterministic() -> None:
    # Check 50 seeds on both 5x5 and 6x6 grids
    for cols, rows in ((5, 5), (6, 6)):
        for seed in range(50):
            maze = generate_maze(cols, rows, 100.0, seed=seed, wall_removal_ratio=0.25)
            assert maze.is_connected()

            # Independent BFS verification
            visited = {(0, 0)}
            queue = deque([(0, 0)])
            while queue:
                r, c = queue.popleft()
                for dr, dc in NEIGHBOR_DIRS:
                    if maze.can_move(r, c, dr, dc):
                        nxt = (r + dr, c + dc)
                        if nxt not in visited:
                            visited.add(nxt)
                            queue.append(nxt)
            assert len(visited) == cols * rows

            # Outer border walls must remain closed
            assert np.all(maze.h_walls[0, :])
            assert np.all(maze.h_walls[rows, :])
            assert np.all(maze.v_walls[:, 0])
            assert np.all(maze.v_walls[:, cols])

            # Spanning tree has (N-1) open passages out of 2*cols*rows - cols - rows interior walls;
            # removing ~25% of remaining interior walls produces cycles (fewer walls than a tree).
            total_interior = (rows - 1) * cols + rows * (cols - 1)
            tree_interior_walls = total_interior - (cols * rows - 1)
            actual_interior_walls = int(np.sum(maze.h_walls[1:rows, :])) + int(
                np.sum(maze.v_walls[:, 1:cols])
            )
            expected_removed = int(tree_interior_walls * 0.25 + 0.5)
            assert actual_interior_walls == tree_interior_walls - expected_removed

    # Determinism across repeated runs & distinction across different seeds
    m1 = generate_maze(5, 5, 100.0, seed=12345)
    m2 = generate_maze(5, 5, 100.0, seed=12345)
    m3 = generate_maze(5, 5, 100.0, seed=54321)
    assert np.array_equal(m1.h_walls, m2.h_walls)
    assert np.array_equal(m1.v_walls, m2.v_walls)
    assert np.array_equal(m1.segments, m2.segments)
    assert not (np.array_equal(m1.h_walls, m3.h_walls) and np.array_equal(m1.v_walls, m3.v_walls))


def test_maze_bfs_shortest_paths() -> None:
    maze = generate_maze(5, 5, 100.0, seed=42)
    n = maze.num_cells
    assert maze.dist_table.shape == (n, n)
    assert maze.next_cell_table.shape == (n, n)
    assert np.array_equal(maze.dist_table, maze.dist_table.T)
    assert np.all(np.diag(maze.dist_table) == 0)

    for src in range(n):
        src_rc = maze.index_to_rc(src)
        for dst in range(n):
            dst_rc = maze.index_to_rc(dst)
            path = maze.get_shortest_path(src_rc, dst_rc)
            assert len(path) == int(maze.dist_table[src, dst]) + 1
            assert path[0] == src_rc
            assert path[-1] == dst_rc
            for (r1, c1), (r2, c2) in zip(path, path[1:]):
                assert abs(r1 - r2) + abs(c1 - c2) == 1
                assert maze.can_move(r1, c1, r2 - r1, c2 - c1)


def test_bullet_reflection_horizontal_and_vertical() -> None:
    walls = np.array(
        [
            [0.0, 0.0, 200.0, 0.0],
            [0.0, 200.0, 200.0, 200.0],
            [0.0, 0.0, 0.0, 200.0],
            [200.0, 0.0, 200.0, 200.0],
        ],
        dtype=np.float64,
    )
    empty_tanks = np.zeros(0, dtype=np.float64)
    empty_alives = np.zeros(0, dtype=np.bool_)

    # Hit top horizontal wall (y = 0) at angle -> (vx, vy) reflects to (vx, -vy)
    vx, vy = 160.0, -200.0
    speed = math.hypot(vx, vy)
    hit_id, nx, ny, nvx, nvy, _, bounces = advance_bullet_step(
        50.0, 3.0, vx, vy, 0.5, 0, 0.05, walls, empty_tanks, empty_tanks, empty_alives, 17.5, 0.15
    )
    assert hit_id == -1
    assert bounces == 1
    assert nvx == pytest.approx(vx, abs=1e-6)
    assert nvy == pytest.approx(-vy, abs=1e-6)
    assert math.hypot(nvx, nvy) == pytest.approx(speed, rel=1e-9)
    assert 0.0 < nx < 200.0 and 0.0 < ny < 200.0

    # Hit right vertical wall (x = 200) -> (vx, vy) reflects to (-vx, vy)
    vx, vy = 220.0, 120.0
    speed = math.hypot(vx, vy)
    hit_id, nx, ny, nvx, nvy, _, bounces = advance_bullet_step(
        196.0, 100.0, vx, vy, 0.5, 0, 0.05, walls, empty_tanks, empty_tanks, empty_alives, 17.5, 0.15
    )
    assert hit_id == -1
    assert bounces == 1
    assert nvx == pytest.approx(-vx, abs=1e-6)
    assert nvy == pytest.approx(vy, abs=1e-6)
    assert math.hypot(nvx, nvy) == pytest.approx(speed, rel=1e-9)
    assert 0.0 < nx < 200.0 and 0.0 < ny < 200.0


def test_bullet_reflection_corner() -> None:
    walls = np.array(
        [
            [0.0, 0.0, 100.0, 0.0],
            [0.0, 100.0, 100.0, 100.0],
            [0.0, 0.0, 0.0, 100.0],
            [100.0, 0.0, 100.0, 100.0],
        ],
        dtype=np.float64,
    )
    empty_tanks = np.zeros(0, dtype=np.float64)
    empty_alives = np.zeros(0, dtype=np.bool_)

    # 45-degree shot directly into top-left corner (0, 0)
    vx, vy = -200.0, -200.0
    hit_id, nx, ny, nvx, nvy, _, bounces = advance_bullet_step(
        5.0, 5.0, vx, vy, 0.5, 0, 0.05, walls, empty_tanks, empty_tanks, empty_alives, 17.5, 0.15
    )
    assert hit_id == -1
    assert bounces >= 2
    assert nvx == pytest.approx(-vx, abs=1e-5)
    assert nvy == pytest.approx(-vy, abs=1e-5)
    assert 0.0 < nx < 100.0 and 0.0 < ny < 100.0

    # Asymmetric shot near bottom-right corner (100, 100)
    vx, vy = 240.0, 120.0
    hit_id, nx, ny, nvx, nvy, _, bounces = advance_bullet_step(
        95.0, 97.0, vx, vy, 0.5, 0, 0.05, walls, empty_tanks, empty_tanks, empty_alives, 17.5, 0.15
    )
    assert hit_id == -1
    assert bounces >= 2
    assert nvx == pytest.approx(-vx, abs=1e-5)
    assert nvy == pytest.approx(-vy, abs=1e-5)
    assert 0.0 < nx < 100.0 and 0.0 < ny < 100.0


def test_bullet_no_tunneling_high_speed() -> None:
    # Single-cell 100x100 box with extreme speed 3000 px/s (100 px per dt=1/30 step)
    box = _open_box_maze(cols=1, rows=1, cell_size=100.0)
    empty_tanks = np.zeros(0, dtype=np.float64)
    empty_alives = np.zeros(0, dtype=np.bool_)

    x, y = 50.0, 50.0
    vx, vy = 2400.0, 1800.0  # speed = 3000 px/s
    dt = 1.0 / 30.0
    for step in range(120):
        _, x, y, vx, vy, _, _ = advance_bullet_step(
            x, y, vx, vy, step * dt, 0, dt, box.segments, empty_tanks, empty_tanks, empty_alives, 17.5, 0.15
        )
        assert 0.0 <= x <= 100.0
        assert 0.0 <= y <= 100.0
        assert math.hypot(vx, vy) == pytest.approx(3000.0, rel=1e-6)

    # Full 5x5 maze with internal thin walls: high-speed bullet stays inside maze bounds and never crosses an internal wall
    maze = generate_maze(5, 5, 100.0, seed=7)
    x, y = maze.cell_center(2, 2)
    vx, vy = 2600.0, -1500.0
    for step in range(100):
        prev_r, prev_c = maze.world_to_cell(x, y)
        _, x, y, vx, vy, _, _ = advance_bullet_step(
            x, y, vx, vy, step * dt, 0, dt, maze.segments, empty_tanks, empty_tanks, empty_alives, 17.5, 0.15
        )
        assert 0.0 <= x <= maze.width
        assert 0.0 <= y <= maze.height
        # Verify the straight-line cell transition (if any adjacent move) wasn't blocked by a wall
        new_r, new_c = maze.world_to_cell(x, y)
        if abs(new_r - prev_r) + abs(new_c - prev_c) == 1:
            assert maze.can_move(prev_r, prev_c, new_r - prev_r, new_c - prev_c)


def test_bullet_lifetime_and_max_bullets() -> None:
    box = _open_box_maze(cols=5, rows=5, cell_size=100.0)
    world = PhysicsWorld(box)
    world.set_tanks(
        [
            Tank(tank_id=0, x=50.0, y=50.0, angle=0.3),
            Tank(tank_id=1, x=450.0, y=450.0, angle=math.pi),
        ]
    )

    # Fire 6 times spaced by cooldown (>0.25s): cap must remain 5 active bullets
    for step_idx in range(60):
        fire = 1 if (step_idx % 10 == 0) else 0
        world.step([[1, 1, fire], [1, 1, 0]])
    assert world.tanks[0].alive
    assert world.tanks[1].alive
    assert len(world.bullets) == 5
    assert world.tanks[0].active_bullets == 5

    # Also verify exact 7.5s (225 * dt) bullet lifetime on a single non-intersecting shot
    world.set_tanks(
        [
            Tank(tank_id=0, x=50.0, y=50.0, angle=0.31),
            Tank(tank_id=1, x=450.0, y=450.0, angle=math.pi),
        ]
    )
    world.step([[1, 1, 1], [1, 1, 0]])
    assert len(world.bullets) == 1
    for _ in range(224):
        res = world.step([[1, 1, 0], [1, 1, 0]])
        assert res["hits"] == []
    assert len(world.bullets) == 1
    assert world.bullets[0].age == pytest.approx(224.0 / 30.0, abs=1e-9)

    world.step([[1, 1, 0], [1, 1, 0]])
    assert len(world.bullets) == 0
    assert world.tanks[0].active_bullets == 0


def test_tank_muzzle_immunity_and_ricochet_self_kill() -> None:
    # 1. Firing in open space (stationary or moving forward) never self-kills
    box = _open_box_maze(cols=3, rows=3, cell_size=100.0)
    world = PhysicsWorld(box)
    world.set_tanks(
        [
            Tank(tank_id=0, x=150.0, y=150.0, angle=0.0),
            Tank(tank_id=1, x=250.0, y=250.0, angle=math.pi),
        ]
    )
    world.step([[2, 1, 1], [1, 1, 0]])
    for _ in range(10):
        world.step([[2, 1, 0], [1, 1, 0]])
    assert world.tanks[0].alive

    # 2. Firing while pressed tightly against a wall must NOT tunnel out or self-kill at t=0
    small_box = _open_box_maze(cols=1, rows=1, cell_size=100.0)
    world_wall = PhysicsWorld(small_box)
    world_wall.set_tanks(
        [
            Tank(tank_id=0, x=86.0, y=50.0, angle=0.0),  # 14 px from right wall x=100
            Tank(tank_id=1, x=20.0, y=20.0, angle=0.0),
        ]
    )
    res0 = world_wall.step([[1, 1, 1], [1, 1, 0]])
    assert res0["killed_ids"] == []
    assert world_wall.tanks[0].alive
    assert len(world_wall.bullets) == 1
    assert 0.0 < world_wall.bullets[0].x < 100.0
    assert world_wall.bullets[0].vx < 0.0  # reflected back inside cell

    # 3. Shooting straight at a wall ~55 px away: tank stays alive during <0.15s, then self-kills after >0.15s
    world_ricochet = PhysicsWorld(small_box)
    world_ricochet.set_tanks(
        [
            Tank(tank_id=0, x=45.0, y=50.0, angle=0.0),  # 55 px from x=100 wall
            Tank(tank_id=1, x=20.0, y=20.0, angle=0.0),
        ]
    )
    world_ricochet.step([[1, 1, 1], [1, 1, 0]])
    assert world_ricochet.tanks[0].alive

    self_killed_at_time = None
    for _ in range(15):  # up to 0.5s
        res = world_ricochet.step([[1, 1, 0], [1, 1, 0]])
        if not world_ricochet.tanks[0].alive:
            self_killed_at_time = res["time"]
            assert (0, 0) in res["hits"]
            break

    assert self_killed_at_time is not None
    assert self_killed_at_time > 0.15

    # 4. Enemy directly in front of muzzle IS killed before 0.15s (no immunity for enemy)
    world_enemy = PhysicsWorld(box)
    world_enemy.set_tanks(
        [
            Tank(tank_id=0, x=100.0, y=150.0, angle=0.0),
            Tank(tank_id=1, x=140.0, y=150.0, angle=math.pi),
        ]
    )
    res_fire = world_enemy.step([[1, 1, 1], [1, 1, 0]])
    for _ in range(3):
        if not world_enemy.tanks[1].alive:
            break
        res_fire = world_enemy.step([[1, 1, 0], [1, 1, 0]])
    assert not world_enemy.tanks[1].alive
    assert world_enemy.tanks[0].alive
    assert res_fire["time"] < 0.15


def test_tank_wall_sliding_and_separation() -> None:
    box = _open_box_maze(cols=1, rows=1, cell_size=100.0)
    world = PhysicsWorld(box)
    # Drive diagonally toward top wall (y=0) — y must clamp at radius while x slides cleanly
    world.set_tanks(
        [
            Tank(tank_id=0, x=30.0, y=15.0, angle=-math.pi / 4.0),
            Tank(tank_id=1, x=80.0, y=80.0, angle=0.0),
        ]
    )
    start_x = world.tanks[0].x
    for _ in range(10):
        world.step([[2, 1, 0], [1, 1, 0]])
    assert world.tanks[0].y >= world.tank_radius - 1e-6
    assert world.tanks[0].x > start_x + 15.0

    # Overlapping tanks separate to >= 2 * tank_radius
    world.set_tanks(
        [
            Tank(tank_id=0, x=50.0, y=50.0, angle=0.0),
            Tank(tank_id=1, x=55.0, y=50.0, angle=math.pi),
        ]
    )
    world.step([[1, 1, 0], [1, 1, 0]])
    dist = math.hypot(world.tanks[1].x - world.tanks[0].x, world.tanks[1].y - world.tanks[0].y)
    assert dist >= 2.0 * world.tank_radius - 1e-6

    # Direct kernel sanity check
    rx, ry = resolve_circle_walls(2.0, 50.0, 14.0, box.segments)
    assert rx >= 14.0 - 1e-6


def test_cast_bounce_ray_direct_and_multi_bounce() -> None:
    # 2x2 arena with a partial divider wall from (100, 100) to (100, 200)
    # Wait: let's build explicit walls for clean analytical bounce geometry
    walls = np.array(
        [
            [0.0, 0.0, 200.0, 0.0],      # top y=0
            [0.0, 200.0, 200.0, 200.0],  # bottom y=200
            [0.0, 0.0, 0.0, 200.0],      # left x=0
            [200.0, 0.0, 200.0, 200.0],  # right x=200
            [100.0, 100.0, 100.0, 200.0],  # divider blocking direct bottom path
        ],
        dtype=np.float64,
    )
    hit_radius = 17.5

    # 1. Direct line-of-sight hit (0 bounces)
    hit_e, hit_s, dist, bounces = cast_bounce_ray(
        30.0, 50.0, 0.0, walls, 10.0, 50.0, 150.0, 50.0, True, hit_radius, max_bounces=3
    )
    assert hit_e == 1 and hit_s == 0 and bounces == 0
    assert dist == pytest.approx(120.0 - hit_radius, abs=1e-4)

    # 2. Direct shot blocked by divider wall (0-bounce max misses)
    hit_e, hit_s, _, bounces = cast_bounce_ray(
        50.0, 150.0, 0.0, walls, 50.0, 150.0, 150.0, 150.0, True, hit_radius, max_bounces=0
    )
    assert hit_e == 0 and bounces == 0

    # 3. 1-bounce bank shot over divider wall off top wall (y=0)
    # From (50, 150) to mirrored enemy (150, -150): dx=100, dy=-300
    angle_1b = math.atan2(-300.0, 100.0)
    hit_e, hit_s, dist_1b, bounces_1b = cast_bounce_ray(
        50.0, 150.0, angle_1b, walls, 30.0, 150.0, 150.0, 150.0, True, hit_radius, max_bounces=3
    )
    assert hit_e == 1 and hit_s == 0 and bounces_1b == 1
    expected_center_dist = math.hypot(100.0, -300.0)
    assert dist_1b == pytest.approx(expected_center_dist - hit_radius, abs=1e-2)

    # 4. 2-bounce bank shot inside open 200x200 box: top wall (y=0) then right wall (x=200)
    open_walls = walls[:4]
    # Origin (50, 50), enemy at (100, 100). Double mirror across y=0 and x=200 -> (300, -100)
    # Vector from (50, 50) to (300, -100) is (250, -150):
    # Hits y=0 at t_y = 50 / (150 / L) => x = 50 + 250*(50/150) = 133.33, then hits x=200, then hits enemy (100, 100)!
    angle_2b = math.atan2(-150.0, 250.0)
    hit_e, hit_s, dist_2b, bounces_2b = cast_bounce_ray(
        50.0, 50.0, angle_2b, open_walls, 20.0, 180.0, 100.0, 100.0, True, hit_radius, max_bounces=3
    )
    assert hit_e == 1 and hit_s == 0 and bounces_2b == 2
    assert dist_2b == pytest.approx(math.hypot(250.0, -150.0) - hit_radius, abs=1e-2)

    # 5. 3-bounce bank shot: succeeds with max_bounces=3, fails with max_bounces=2
    # Mirror enemy (150, 150) across y=0 -> (150, -150), x=200 -> (250, -150), y=200 -> (250, 550)
    # Origin (50, 50) -> target (250, 550): vector (200, 500)? Wait:
    # Let's bounce bottom (y=200) -> right (x=200) -> top (y=0) -> enemy (100, 100):
    # Mirror (100, 100) across y=0 -> (100, -100), across x=200 -> (300, -100), across y=200 -> (300, 500)
    #Wait: from (50, 150) to (300, 500): dx=250, dy=350:
    # 1st hit y=200 (dy>0): x = 50 + 250*(50/350) = 85.71 < 200
    # 2nd hit x=200 (dx>0): y = 200 - 350*((200-85.71)/250) = 40.0 > 0
    # 3rd hit y=0 (dy<0): x = 200 - 250*(40/350) = 171.43 > 0
    # Then heads to (100, 100)!
    angle_3b = math.atan2(350.0, 250.0)
    hit_e3, _, _, b3 = cast_bounce_ray(
        50.0, 150.0, angle_3b, open_walls, 20.0, 20.0, 100.0, 100.0, True, hit_radius, max_bounces=3
    )
    assert hit_e3 == 1 and b3 == 3
    hit_e2, _, _, _ = cast_bounce_ray(
        50.0, 150.0, angle_3b, open_walls, 20.0, 20.0, 100.0, 100.0, True, hit_radius, max_bounces=2
    )
    assert hit_e2 == 0

    # 6. Bounce-back self-hit detection when shooting straight at a wall past min_self_hit_dist
    hit_e_s, hit_s_s, _, b_self = cast_bounce_ray(
        63.0, 50.0, 0.0, open_walls, 45.0, 50.0, 150.0, 150.0, True, hit_radius, max_bounces=3, min_self_hit_dist=39.0
    )
    assert hit_e_s == 0 and hit_s_s == 1 and b_self == 1
