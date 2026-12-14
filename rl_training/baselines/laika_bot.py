"""Full LaikaBot AI: 1-2 bounce predictive dodge, lead+ricochet 360 aim, and shoot-and-scoot."""

from __future__ import annotations

from collections import deque
import math

from rl_training.engine.maze import Mulberry32
from rl_training.engine.physics import PhysicsWorld, ray_nearest_wall, wrap_angle


class LaikaBot:
    """Full tactical classical AI (Laika Pro) built on Numba-accelerated physics kernels."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = Mulberry32(seed)
        self._pos_history: deque[tuple[float, float]] = deque(maxlen=20)
        self._unstuck_steps: int = 0
        self._unstuck_turn: int = 0
        self._last_move: int = 1
        self._prev_enemy_pos: tuple[float, float] | None = None
        self._enemy_vel: tuple[float, float] = (0.0, 0.0)
        self._aim_stall_ticks: int = 0
        self._aim_cooldown_ticks: int = 0
        self._last_aim_turn: int = 1
        self._aim_osc_count: int = 0
        self._stationary_ticks: int = 0
        self._dodging: bool = False
        self._smooth_dodge_x: float = 0.0
        self._smooth_dodge_y: float = 0.0
        self._dodge_dir_move: int = 1
        self._dodge_commit_ticks: int = 0
        self._in_aim_lock: bool = False
        self._scoot_ticks: int = 0
        self._scoot_dx: float = 0.0
        self._scoot_dy: float = 0.0
        self._scoot_move: int = 1
        self._committed_move: int = 1
        self._move_hold_ticks: int = 0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = Mulberry32(seed)
        self._pos_history.clear()
        self._unstuck_steps = 0
        self._unstuck_turn = 0
        self._last_move = 1
        self._prev_enemy_pos = None
        self._enemy_vel = (0.0, 0.0)
        self._aim_stall_ticks = 0
        self._aim_cooldown_ticks = 0
        self._last_aim_turn = 1
        self._aim_osc_count = 0
        self._stationary_ticks = 0
        self._dodging = False
        self._smooth_dodge_x = 0.0
        self._smooth_dodge_y = 0.0
        self._dodge_dir_move = 1
        self._dodge_commit_ticks = 0
        self._in_aim_lock = False
        self._scoot_ticks = 0
        self._scoot_dx = 0.0
        self._scoot_dy = 0.0
        self._scoot_move = 1
        self._committed_move = 1
        self._move_hold_ticks = 0

    def _update_enemy_velocity(self, world: PhysicsWorld, tank_id: int) -> tuple[float, float]:
        enemy = world.tanks[1 - tank_id] if len(world.tanks) >= 2 else None
        if enemy is None or not enemy.alive:
            self._prev_enemy_pos = None
            self._enemy_vel = (0.0, 0.0)
            return 0.0, 0.0

        if self._prev_enemy_pos is None:
            self._prev_enemy_pos = (enemy.x, enemy.y)
            self._enemy_vel = (0.0, 0.0)
            return 0.0, 0.0

        raw_vx = (enemy.x - self._prev_enemy_pos[0]) / max(1e-6, world.dt)
        raw_vy = (enemy.y - self._prev_enemy_pos[1]) / max(1e-6, world.dt)
        spd = math.hypot(raw_vx, raw_vy)
        max_spd = world.forward_speed * 1.15
        if spd > max_spd:
            raw_vx = (raw_vx / spd) * max_spd
            raw_vy = (raw_vy / spd) * max_spd

        evx = 0.6 * self._enemy_vel[0] + 0.4 * raw_vx
        evy = 0.6 * self._enemy_vel[1] + 0.4 * raw_vy
        self._prev_enemy_pos = (enemy.x, enemy.y)
        self._enemy_vel = (evx, evy)
        return evx, evy

    def _steer_toward_world_vec(
        self, tank_angle: float, vx: float, vy: float, allow_reverse: bool = False
    ) -> tuple[int, int]:
        desired_angle = math.atan2(vy, vx)
        diff_fwd = wrap_angle(desired_angle - tank_angle)
        if allow_reverse:
            diff_bwd = wrap_angle(desired_angle - (tank_angle + math.pi))
            if abs(diff_bwd) + 0.22 < abs(diff_fwd):
                turn_act = 2 if diff_bwd > 0.10 else (0 if diff_bwd < -0.10 else 1)
                return 0, turn_act

        turn_act = 2 if diff_fwd > 0.09 else (0 if diff_fwd < -0.09 else 1)
        move_act = 2 if abs(diff_fwd) < 1.15 else 1
        return move_act, turn_act

    def _steer_with_fixed_move(
        self, tank_angle: float, vx: float, vy: float, fixed_move: int
    ) -> int:
        desired_angle = math.atan2(vy, vx)
        if fixed_move == 0:
            diff_bwd = wrap_angle(desired_angle - (tank_angle + math.pi))
            return 2 if diff_bwd > 0.10 else (0 if diff_bwd < -0.10 else 1)
        diff_fwd = wrap_angle(desired_angle - tank_angle)
        return 2 if diff_fwd > 0.09 else (0 if diff_fwd < -0.09 else 1)

    def _apply_move_smooth(self, move_act: int, emergency: bool = False) -> int:
        if (
            not emergency
            and self._move_hold_ticks > 0
            and self._committed_move in (0, 2)
            and move_act in (0, 2)
            and move_act != self._committed_move
        ):
            self._move_hold_ticks -= 1
            return self._committed_move
        if move_act in (0, 2) and move_act != self._committed_move:
            self._committed_move = move_act
            self._move_hold_ticks = 3
        elif self._move_hold_ticks > 0:
            self._move_hold_ticks -= 1
        return move_act

    def _pick_scoot_direction(
        self, world: PhysicsWorld, tank_id: int, enemy_tank: Any
    ) -> tuple[float, float]:
        self_tank = world.tanks[tank_id]
        dx_raw = self_tank.x - enemy_tank.x
        dy_raw = self_tank.y - enemy_tank.y
        dist = math.hypot(dx_raw, dy_raw)
        if dist > 1e-6:
            ax, ay = dx_raw / dist, dy_raw / dist
        else:
            ax, ay = -math.cos(self_tank.angle), -math.sin(self_tank.angle)

        candidates = (
            (ax, ay, 20.0 if dist < 150.0 else 0.0),
            (-ay, ax, 15.0 if dist >= 150.0 else 0.0),
            (ay, -ax, 15.0 if dist >= 150.0 else 0.0),
        )
        best_score = -1e18
        best_vec = (ax, ay)
        for cx, cy, pref in candidates:
            hw, wt, _, _, _ = ray_nearest_wall(
                self_tank.x, self_tank.y, cx, cy, 90.0, world.maze.segments, -1, world.eps
            )
            clearance = wt if hw else 90.0
            score = clearance + pref
            if score > best_score:
                best_score = score
                best_vec = (cx, cy)
        return best_vec

    def _check_safe_fire(
        self, world: PhysicsWorld, tank_id: int, evx: float, evy: float
    ) -> int:
        self_tank = world.tanks[tank_id]
        enemy_tank = world.tanks[1 - tank_id] if len(world.tanks) >= 2 else None
        if enemy_tank is None or not enemy_tank.alive:
            return 0
        if self_tank.active_bullets >= world.max_bullets or self_tank.fire_cooldown_timer > 1e-9:
            return 0

        hit_e0, hit_s0, dist0, b0 = world.cast_bounce_ray_from_tank(tank_id, 0.0)
        lead_hit = False
        if hit_e0 == 0 and math.hypot(evx, evy) > 20.0:
            # Check if barrel already aligns with predicted lead trajectory in direct LOS
            found, best_rel, _, best_b = world.scan_laika_aim_from_tank(tank_id, evx, evy, 620.0)
            if found == 1 and best_b == 0 and abs(best_rel) <= 0.065:
                lead_hit = True

        if not ((hit_e0 == 1 and hit_s0 == 0 and b0 <= 2 and dist0 < 620.0) or lead_hit):
            return 0

        guard_rad = math.radians(4.0)
        _, hit_sl, _, _ = world.cast_bounce_ray_from_tank(tank_id, -guard_rad)
        _, hit_sr, _, _ = world.cast_bounce_ray_from_tank(tank_id, guard_rad)
        if hit_sl != 0 or hit_sr != 0:
            return 0

        if b0 >= 1 and not lead_hit:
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
            if hit_fw and fw_t < world.tank_radius + 11.0:
                return 0

        return 1

    def act(self, world: PhysicsWorld, tank_id: int) -> list[int]:
        self_tank = world.tanks[tank_id]
        if not self_tank.alive:
            return [1, 1, 0]

        enemy_tank = world.tanks[1 - tank_id] if len(world.tanks) >= 2 else None
        evx, evy = self._update_enemy_velocity(world, tank_id)

        # Anti-stuck recovery
        self._pos_history.append((self_tank.x, self_tank.y))
        if self._unstuck_steps > 0:
            self._unstuck_steps -= 1
            self._last_move = 0
            return [0, self._unstuck_turn, 0]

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
                self._in_aim_lock = False
                self._dodging = False
                self._smooth_dodge_x = 0.0
                self._smooth_dodge_y = 0.0
                self._dodge_dir_move = 1
                self._dodge_commit_ticks = 0
                self._scoot_ticks = 0
                self._scoot_move = 1
                self._committed_move = 0
                self._move_hold_ticks = 4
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
                self._in_aim_lock = False
                self._dodging = False
                self._smooth_dodge_x = 0.0
                self._smooth_dodge_y = 0.0
                self._dodge_dir_move = 1
                self._dodge_commit_ticks = 0
                self._scoot_ticks = 0
                self._scoot_move = 1
                self._committed_move = 0
                self._move_hold_ticks = 4
                self._last_move = 0
                return [0, self._unstuck_turn, 0]

        # 1. Safe Fire check & LOS-gated close-range Shoot-and-Scoot trigger
        enemy_dist = (
            math.hypot(enemy_tank.x - self_tank.x, enemy_tank.y - self_tank.y)
            if (enemy_tank is not None and enemy_tank.alive)
            else 1e9
        )
        has_los = False
        if enemy_tank is not None and enemy_tank.alive and enemy_dist > 1e-6:
            hw_los, wt_los, _, _, _ = ray_nearest_wall(
                self_tank.x,
                self_tank.y,
                (enemy_tank.x - self_tank.x) / enemy_dist,
                (enemy_tank.y - self_tank.y) / enemy_dist,
                enemy_dist,
                world.maze.segments,
                -1,
                world.eps,
            )
            has_los = not (hw_los and wt_los < enemy_dist - 2.0)

        fire_act = self._check_safe_fire(world, tank_id, evx, evy)
        if fire_act == 1:
            self._aim_stall_ticks = 0
            self._aim_osc_count = 0
            self._last_aim_turn = 1
            self._stationary_ticks = 0
            self._in_aim_lock = False
            if enemy_tank is not None and enemy_tank.alive and enemy_dist < 180.0 and has_los:
                sdx, sdy = self._pick_scoot_direction(world, tank_id, enemy_tank)
                self._scoot_dx = sdx
                self._scoot_dy = sdy
                self._scoot_ticks = 5
                sc_move, _ = self._steer_toward_world_vec(
                    self_tank.angle, sdx, sdy, allow_reverse=True
                )
                self._scoot_move = sc_move

        # 2. 1-2 Bounce Predictive Dodge with hysteresis, EMA smoothing, and 5-tick move commit
        urgency, dodge_ux, dodge_uy = world.compute_predictive_dodge_from_tank(tank_id)
        if not self._dodging and urgency > 0.34:
            self._dodging = True
        elif self._dodging and urgency < 0.16:
            self._dodging = False

        if self._dodging:
            self._aim_stall_ticks = 0
            self._aim_osc_count = 0
            self._last_aim_turn = 1
            self._in_aim_lock = False
            self._scoot_ticks = 0
            if urgency > 1e-6:
                if math.hypot(self._smooth_dodge_x, self._smooth_dodge_y) <= 1e-6:
                    self._smooth_dodge_x = dodge_ux
                    self._smooth_dodge_y = dodge_uy
                else:
                    sx = 0.55 * self._smooth_dodge_x + 0.45 * dodge_ux
                    sy = 0.55 * self._smooth_dodge_y + 0.45 * dodge_uy
                    sm = math.hypot(sx, sy)
                    if sm > 1e-6:
                        self._smooth_dodge_x = sx / sm
                        self._smooth_dodge_y = sy / sm

            move_act, turn_act = self._steer_toward_world_vec(
                self_tank.angle, self._smooth_dodge_x, self._smooth_dodge_y, allow_reverse=True
            )
            if (
                self._dodge_commit_ticks > 0
                and self._dodge_dir_move in (0, 2)
                and move_act != self._dodge_dir_move
                and urgency < 0.85
            ):
                move_act = self._dodge_dir_move
                turn_act = self._steer_with_fixed_move(
                    self_tank.angle, self._smooth_dodge_x, self._smooth_dodge_y, move_act
                )
                self._dodge_commit_ticks -= 1
            else:
                if move_act in (0, 2) and move_act != self._dodge_dir_move:
                    self._dodge_dir_move = move_act
                    self._dodge_commit_ticks = 5
                elif self._dodge_commit_ticks > 0:
                    self._dodge_commit_ticks -= 1

            self._committed_move = move_act
            self._move_hold_ticks = 0
            self._last_move = move_act
            return [move_act, turn_act, fire_act]

        self._smooth_dodge_x = 0.0
        self._smooth_dodge_y = 0.0
        self._dodge_commit_ticks = 0
        self._dodge_dir_move = 1

        # 2.5 Shoot-and-Scoot: move into cover smoothly right after firing (exit as soon as ready to fire again)
        if self._scoot_ticks > 0:
            if fire_act == 0 and self_tank.fire_cooldown_timer <= 1e-9:
                self._scoot_ticks = 0
            else:
                self._scoot_ticks -= 1
                if self._scoot_move in (0, 2):
                    move_act = self._scoot_move
                    turn_act = self._steer_with_fixed_move(
                        self_tank.angle, self._scoot_dx, self._scoot_dy, move_act
                    )
                else:
                    move_act, turn_act = self._steer_toward_world_vec(
                        self_tank.angle, self._scoot_dx, self._scoot_dy, allow_reverse=True
                    )
                move_act = self._apply_move_smooth(move_act, False)
                self._last_move = move_act
                return [move_act, turn_act, fire_act]

        # 3. Long-Range Lead + Ricochet Aim Lock (620px, up to 2 bounces)
        can_fire = (
            self_tank.active_bullets < world.max_bullets
            and self_tank.fire_cooldown_timer <= 1e-9
        )
        if self._aim_cooldown_ticks > 0:
            self._aim_cooldown_ticks -= 1
        elif can_fire and enemy_tank is not None and enemy_tank.alive:
            found, best_rel, _, _ = world.scan_laika_aim_from_tank(
                tank_id, evx, evy, 620.0
            )
            if found == 1:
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
                        self._aim_osc_count += 2 if abs(best_rel) > 0.35 else 1
                    if turn_act != 1:
                        self._last_aim_turn = turn_act

                    if abs(best_rel) < 0.14 or enemy_dist <= 260.0:
                        move_act = 1
                    elif abs(best_rel) < 1.00 and enemy_dist > 260.0:
                        bfs_dx, bfs_dy, _ = world.maze.get_bfs_direction(
                            self_tank.x, self_tank.y, enemy_tank.x, enemy_tank.y
                        )
                        fwd_dot = bfs_dx * math.cos(self_tank.angle) + bfs_dy * math.sin(self_tank.angle)
                        move_act = 2 if fwd_dot > 0.30 else 1
                    else:
                        move_act = 1

                    if move_act == 1 and fire_act == 0:
                        self._aim_stall_ticks += 1
                    else:
                        self._aim_stall_ticks = 0

                    if self._aim_osc_count >= 2 or self._aim_stall_ticks >= 14:
                        self._aim_cooldown_ticks = 16
                    else:
                        self._in_aim_lock = True
                        move_act = self._apply_move_smooth(move_act, False)
                        self._last_move = move_act
                        return [move_act, turn_act, fire_act]

        if self._in_aim_lock and fire_act == 0 and self._aim_cooldown_ticks == 0:
            self._aim_cooldown_ticks = 4
        self._in_aim_lock = False
        self._aim_stall_ticks = 0
        self._aim_osc_count = 0
        self._last_aim_turn = 1

        # 4. LOS-Gated Tactical Spacing (< 150px) + Smooth BFS Pursuit
        if enemy_tank is not None and enemy_tank.alive:
            if enemy_dist < 150.0 and has_los:
                nav_dx, nav_dy = self._pick_scoot_direction(world, tank_id, enemy_tank)
                move_act, turn_act = self._steer_toward_world_vec(
                    self_tank.angle, nav_dx, nav_dy, allow_reverse=True
                )
                move_act = self._apply_move_smooth(move_act, False)
                self._last_move = move_act
                return [move_act, turn_act, fire_act]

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
                move_act = self._apply_move_smooth(move_act, False)
                self._last_move = move_act
                return [move_act, turn_act, fire_act]

        self._last_move = 1
        return [1, 1, fire_act]
