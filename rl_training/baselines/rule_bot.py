"""Classical AI baseline bots: RandomBot, TargetBot, and RuleBasedBot (Laika-lite)."""

from __future__ import annotations

from collections import deque
import math

from rl_training.engine.maze import Mulberry32
from rl_training.engine.physics import PhysicsWorld, ray_nearest_wall, wrap_angle


class RandomBot:
    """Deterministic uniform-random baseline bot over MultiDiscrete([3, 3, 2])."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = Mulberry32(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = Mulberry32(seed)

    def act(self, world: PhysicsWorld, tank_id: int) -> list[int]:
        del world, tank_id
        return [self._rng.next_int(3), self._rng.next_int(3), self._rng.next_int(2)]


class TargetBot:
    """Simple target bot (stationary or slow wander) for Curriculum Stage 1."""

    def __init__(self, move_speed_mode: str = "stationary", seed: int = 0) -> None:
        self.move_speed_mode = move_speed_mode
        self._rng = Mulberry32(seed)
        self._step_counter = 0
        self._current_turn = 1

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = Mulberry32(seed)
        self._step_counter = 0
        self._current_turn = 1

    def act(self, world: PhysicsWorld, tank_id: int) -> list[int]:
        del world, tank_id
        if self.move_speed_mode == "stationary":
            return [1, 1, 0]
        self._step_counter += 1
        if self._step_counter % 20 == 0:
            self._current_turn = self._rng.next_int(3)
        move = 2 if (self._step_counter % 3 != 0) else 1
        return [move, self._current_turn, 0]


class RuleBasedBot:
    """Laika-lite classical AI: BFS pathfinding + Bounce Raycast aim + Potential-Field dodge."""

    _SCAN_ANGLES_DEG: tuple[float, ...] = (
        0.0,
        -6.0,
        6.0,
        -12.0,
        12.0,
        -18.0,
        18.0,
        -26.0,
        26.0,
        -36.0,
        36.0,
        -48.0,
        48.0,
        -65.0,
        65.0,
        -90.0,
        90.0,
    )

    def __init__(self, seed: int = 0) -> None:
        self._rng = Mulberry32(seed)
        self._pos_history: deque[tuple[float, float]] = deque(maxlen=20)
        self._unstuck_steps: int = 0
        self._unstuck_turn: int = 0
        self._last_move: int = 1
        self._aim_stall_ticks: int = 0
        self._aim_cooldown_ticks: int = 0
        self._last_aim_turn: int = 1
        self._aim_osc_count: int = 0
        self._stationary_ticks: int = 0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = Mulberry32(seed)
        self._pos_history.clear()
        self._unstuck_steps = 0
        self._unstuck_turn = 0
        self._last_move = 1
        self._aim_stall_ticks = 0
        self._aim_cooldown_ticks = 0
        self._last_aim_turn = 1
        self._aim_osc_count = 0
        self._stationary_ticks = 0

    def _compute_dodge_vector(self, world: PhysicsWorld, tank_id: int) -> tuple[float, float, float]:
        """Compute repulsive potential-field vector (dx, dy, urgency) from threatening bullets."""
        self_tank = world.tanks[tank_id]
        walls = world.maze.segments
        dodge_x = 0.0
        dodge_y = 0.0
        max_urgency = 0.0

        for b in world.bullets:
            if b.owner_id == tank_id and b.bounces == 0 and b.age < world.self_immunity_time:
                continue

            rx = b.x - self_tank.x
            ry = b.y - self_tank.y
            dist = math.hypot(rx, ry)
            if dist > 220.0 or dist <= 1e-6:
                continue

            # Ignore bullets shielded by an intervening wall
            hit_w, wall_t, _, _, _ = ray_nearest_wall(
                b.x, b.y, -rx / dist, -ry / dist, dist, walls, -1, world.eps
            )
            if hit_w and wall_t < dist - 2.0:
                continue

            v_sq = b.vx * b.vx + b.vy * b.vy
            if v_sq <= 1e-6:
                continue
            dot = rx * b.vx + ry * b.vy
            t_cpa = min(0.9, max(0.0, -dot / v_sq))
            cx = rx + b.vx * t_cpa
            cy = ry + b.vy * t_cpa
            cpa_dist = math.hypot(cx, cy)

            danger_radius = world.hit_radius + 18.0
            if cpa_dist < danger_radius:
                if cpa_dist > 1e-3:
                    px = -cx / cpa_dist
                    py = -cy / cpa_dist
                else:
                    speed = math.sqrt(v_sq)
                    px = -b.vy / speed
                    py = b.vx / speed
                weight = 1.0 / ((t_cpa + 0.08) * (cpa_dist + 4.0))
                dodge_x += px * weight
                dodge_y += py * weight
                if weight > max_urgency:
                    max_urgency = weight

        # Mild wall repulsion during dodge so tank avoids backing straight into a wall
        if max_urgency > 0.0:
            for ang_deg in (0.0, 90.0, 180.0, 270.0):
                ang = math.radians(ang_deg)
                wx = math.cos(ang)
                wy = math.sin(ang)
                hit_w, wall_t, _, _, _ = ray_nearest_wall(
                    self_tank.x, self_tank.y, wx, wy, world.tank_radius + 10.0, walls, -1, world.eps
                )
                if hit_w and wall_t < world.tank_radius + 8.0:
                    w_push = 0.03 / max(1.0, wall_t - world.tank_radius + 2.0)
                    dodge_x -= wx * w_push
                    dodge_y -= wy * w_push

        return dodge_x, dodge_y, math.hypot(dodge_x, dodge_y)

    def _steer_toward_world_vec(
        self, tank_angle: float, vx: float, vy: float, allow_reverse: bool = False
    ) -> tuple[int, int]:
        """Convert desired world direction (vx, vy) into (move_act, turn_act)."""
        desired_angle = math.atan2(vy, vx)
        diff_fwd = wrap_angle(desired_angle - tank_angle)
        if allow_reverse:
            diff_bwd = wrap_angle(desired_angle - (tank_angle + math.pi))
            if abs(diff_bwd) + 0.25 < abs(diff_fwd):
                turn_act = 2 if diff_bwd > 0.12 else (0 if diff_bwd < -0.12 else 1)
                return 0, turn_act

        turn_act = 2 if diff_fwd > 0.10 else (0 if diff_fwd < -0.10 else 1)
        move_act = 2 if abs(diff_fwd) < 1.15 else 1
        return move_act, turn_act

    def _find_best_aim_angle(self, world: PhysicsWorld, tank_id: int) -> float | None:
        """Scan candidate angles around barrel and verify fire-safety guard."""
        found, best_rel, _, best_b = world.scan_best_bounce_shot_from_tank(tank_id, 520.0)
        if found != 1:
            return None

        guard_rad = math.radians(4.0)
        _, hit_sl, _, _ = world.cast_bounce_ray_from_tank(tank_id, best_rel - guard_rad)
        _, hit_sr, _, _ = world.cast_bounce_ray_from_tank(tank_id, best_rel + guard_rad)
        if hit_sl != 0 or hit_sr != 0:
            return None

        if best_b >= 1:
            self_tank = world.tanks[tank_id]
            aim_angle = self_tank.angle + best_rel
            hit_fw, fw_t, _, _, _ = ray_nearest_wall(
                self_tank.x,
                self_tank.y,
                math.cos(aim_angle),
                math.sin(aim_angle),
                world.tank_radius + 14.0,
                world.maze.segments,
                -1,
                world.eps,
            )
            if hit_fw and fw_t < world.tank_radius + 10.0:
                return None

        return float(best_rel)

    def act(self, world: PhysicsWorld, tank_id: int) -> list[int]:
        self_tank = world.tanks[tank_id]
        if not self_tank.alive:
            return [1, 1, 0]

        enemy_tank = world.tanks[1 - tank_id] if len(world.tanks) >= 2 else None

        # Update position history for anti-stuck detection
        self._pos_history.append((self_tank.x, self_tank.y))
        if self._unstuck_steps > 0:
            self._unstuck_steps -= 1
            move_act = 0
            turn_act = self._unstuck_turn
            self._last_move = move_act
            return [move_act, turn_act, 0]

        if len(self._pos_history) == self._pos_history.maxlen:
            ox, oy = self._pos_history[0]
            moved = math.hypot(self_tank.x - ox, self_tank.y - oy)
            if moved < 3.0:
                self._stationary_ticks += 1
            else:
                self._stationary_ticks = 0

            if self._last_move != 1 and moved < 3.0:
                self._unstuck_steps = 10
                self._unstuck_turn = 2 if (self._rng.next_int(2) == 0) else 0
                self._pos_history.clear()
                self._stationary_ticks = 0
                self._aim_stall_ticks = 0
                self._aim_osc_count = 0
                self._last_aim_turn = 1
                self._last_move = 0
                return [0, self._unstuck_turn, 0]

            if self._stationary_ticks >= 25:
                self._unstuck_steps = 10
                self._unstuck_turn = 2 if (self._rng.next_int(2) == 0) else 0
                self._aim_cooldown_ticks = 18
                self._pos_history.clear()
                self._stationary_ticks = 0
                self._aim_stall_ticks = 0
                self._aim_osc_count = 0
                self._last_aim_turn = 1
                self._last_move = 0
                return [0, self._unstuck_turn, 0]

        # 1. Safe Fire evaluation on current barrel
        can_fire = (
            self_tank.active_bullets < world.max_bullets
            and self_tank.fire_cooldown_timer <= 1e-9
        )
        fire_act = 0
        if can_fire and enemy_tank is not None and enemy_tank.alive:
            hit_e0, hit_s0, dist0, b0 = world.cast_bounce_ray_from_tank(tank_id, 0.0)
            if hit_e0 == 1 and hit_s0 == 0 and b0 <= 2 and dist0 < 520.0:
                _, hit_sl, _, _ = world.cast_bounce_ray_from_tank(tank_id, math.radians(-4.0))
                _, hit_sr, _, _ = world.cast_bounce_ray_from_tank(tank_id, math.radians(4.0))
                if hit_sl == 0 and hit_sr == 0:
                    if b0 == 0:
                        fire_act = 1
                    else:
                        hit_fw, fw_t, _, _, _ = ray_nearest_wall(
                            self_tank.x,
                            self_tank.y,
                            math.cos(self_tank.angle),
                            math.sin(self_tank.angle),
                            world.tank_radius + 14.0,
                            world.maze.segments,
                            -1,
                            world.eps,
                        )
                        if not hit_fw or fw_t >= world.tank_radius + 10.0:
                            fire_act = 1

        if fire_act == 1:
            self._aim_stall_ticks = 0
            self._aim_osc_count = 0
            self._last_aim_turn = 1
            self._stationary_ticks = 0

        # 2. Potential-Field Bullet Dodge
        dodge_x, dodge_y, dodge_mag = self._compute_dodge_vector(world, tank_id)
        if dodge_mag > 0.04:
            self._aim_stall_ticks = 0
            self._aim_osc_count = 0
            self._last_aim_turn = 1
            move_act, turn_act = self._steer_toward_world_vec(
                self_tank.angle, dodge_x, dodge_y, allow_reverse=True
            )
            self._last_move = move_act
            return [move_act, turn_act, fire_act]

        # 3. Bounce-Raycast Aim Lock
        if self._aim_cooldown_ticks > 0:
            self._aim_cooldown_ticks -= 1
        elif can_fire and enemy_tank is not None and enemy_tank.alive:
            best_rel = self._find_best_aim_angle(world, tank_id)
            if best_rel is not None:
                turn_act = 2 if best_rel > 0.06 else (0 if best_rel < -0.06 else 1)
                if turn_act == 1 and fire_act == 0:
                    self._aim_cooldown_ticks = 10
                else:
                    if (
                        fire_act == 0
                        and turn_act != 1
                        and self._last_aim_turn != 1
                        and turn_act == (2 - self._last_aim_turn)
                    ):
                        self._aim_osc_count += 1
                    if turn_act != 1:
                        self._last_aim_turn = turn_act

                    if abs(best_rel) < 0.25:
                        move_act = 1
                    else:
                        bfs_dx, bfs_dy, _ = world.maze.get_bfs_direction(
                            self_tank.x, self_tank.y, enemy_tank.x, enemy_tank.y
                        )
                        fwd_dot = bfs_dx * math.cos(self_tank.angle) + bfs_dy * math.sin(self_tank.angle)
                        move_act = 2 if fwd_dot > 0.35 else 1

                    if move_act == 1 and fire_act == 0:
                        self._aim_stall_ticks += 1
                    else:
                        self._aim_stall_ticks = 0

                    if self._aim_osc_count >= 2 or self._aim_stall_ticks >= 14:
                        self._aim_cooldown_ticks = 16
                    else:
                        self._last_move = move_act
                        return [move_act, turn_act, fire_act]

        self._aim_stall_ticks = 0
        self._aim_osc_count = 0
        self._last_aim_turn = 1

        # 4. BFS Pathfinding Navigation with corner doorway smoothing
        if enemy_tank is not None and enemy_tank.alive:
            sr, sc = world.maze.world_to_cell(self_tank.x, self_tank.y)
            tr, tc = world.maze.world_to_cell(enemy_tank.x, enemy_tank.y)
            src_idx = world.maze.cell_index(sr, sc)
            dst_idx = world.maze.cell_index(tr, tc)

            if src_idx == dst_idx:
                nav_dx = enemy_tank.x - self_tank.x
                nav_dy = enemy_tank.y - self_tank.y
            else:
                next_idx = int(world.maze.next_cell_table[src_idx, dst_idx])
                nr, nc = world.maze.index_to_rc(next_idx)
                tx, ty = world.maze.cell_center(nr, nc)
                vx = tx - self_tank.x
                vy = ty - self_tank.y
                dist_next = math.hypot(vx, vy)
                if dist_next > 1e-6:
                    hit_w, wall_t, _, _, _ = ray_nearest_wall(
                        self_tank.x,
                        self_tank.y,
                        vx / dist_next,
                        vy / dist_next,
                        dist_next,
                        world.maze.segments,
                        -1,
                        world.eps,
                    )
                    if hit_w and wall_t < dist_next - 2.0:
                        # Steer toward doorway midpoint between current cell and next cell
                        cx, cy = world.maze.cell_center(sr, sc)
                        tx = 0.5 * (cx + tx)
                        ty = 0.5 * (cy + ty)
                        vx = tx - self_tank.x
                        vy = ty - self_tank.y
                nav_dx, nav_dy = vx, vy

            if math.hypot(nav_dx, nav_dy) > 1e-6:
                move_act, turn_act = self._steer_toward_world_vec(
                    self_tank.angle, nav_dx, nav_dy, allow_reverse=False
                )
                self._last_move = move_act
                return [move_act, turn_act, fire_act]

        self._last_move = 1
        return [1, 1, fire_act]
