"""Fixed-timestep 2D physics engine with optional Numba JIT acceleration."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from .config import load_config
from .maze import Maze

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

    def njit(*args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def decorator(func: Any) -> Any:
            return func

        return decorator


TWO_PI = 2.0 * math.pi

WIDE_SCAN_ANGLES_RAD = np.radians(
    np.array(
        [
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
        ],
        dtype=np.float64,
    )
)

LAIKA_SCAN_ANGLES_RAD = np.radians(
    np.array(
        [
            0.0,
            -3.0,
            3.0,
            -6.0,
            6.0,
            -10.0,
            10.0,
            -15.0,
            15.0,
            -20.0,
            20.0,
            -28.0,
            28.0,
            -38.0,
            38.0,
            -50.0,
            50.0,
            -65.0,
            65.0,
            -80.0,
            80.0,
            -100.0,
            100.0,
            -125.0,
            125.0,
            -150.0,
            150.0,
            180.0,
        ],
        dtype=np.float64,
    )
)


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi)."""
    wrapped = (angle + math.pi) % TWO_PI - math.pi
    return wrapped


@njit(cache=True)
def resolve_circle_walls(
    x: float,
    y: float,
    radius: float,
    walls: np.ndarray,
    iterations: int = 4,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Iteratively resolve circle-vs-line-segment collisions for smooth wall sliding."""
    n_walls = walls.shape[0]
    r_sq = radius * radius
    eps_sq = eps * eps

    for _ in range(iterations):
        for i in range(n_walls):
            x1 = walls[i, 0]
            y1 = walls[i, 1]
            x2 = walls[i, 2]
            y2 = walls[i, 3]

            wx = x2 - x1
            wy = y2 - y1
            seg_len_sq = wx * wx + wy * wy
            if seg_len_sq <= eps_sq:
                continue

            u = ((x - x1) * wx + (y - y1) * wy) / seg_len_sq
            if u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0

            cx = x1 + u * wx
            cy = y1 + u * wy
            dx = x - cx
            dy = y - cy
            dist_sq = dx * dx + dy * dy

            if dist_sq < r_sq:
                if dist_sq > eps_sq:
                    dist = math.sqrt(dist_sq)
                    push = radius - dist
                    x += (dx / dist) * push
                    y += (dy / dist) * push
                else:
                    seg_len = math.sqrt(seg_len_sq)
                    nx = -wy / seg_len
                    ny = wx / seg_len
                    x += nx * radius
                    y += ny * radius

    return x, y


@njit(cache=True)
def ray_nearest_wall(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    max_dist: float,
    walls: np.ndarray,
    ignore_wall_idx: int = -1,
    eps: float = 1e-6,
) -> tuple[bool, float, float, float, int]:
    """Find nearest wall intersection for unit ray (ox, oy) + t*(dx, dy), t in [0, max_dist]."""
    n_walls = walls.shape[0]
    best_t = max_dist + 1.0
    best_nx = 0.0
    best_ny = 0.0
    best_idx = -1
    hit = False
    u_tol = 1e-9

    for i in range(n_walls):
        x1 = walls[i, 0]
        y1 = walls[i, 1]
        x2 = walls[i, 2]
        y2 = walls[i, 3]

        sx = x2 - x1
        sy = y2 - y1
        denom = dx * sy - dy * sx
        if abs(denom) <= 1e-12:
            continue

        rx = x1 - ox
        ry = y1 - oy
        t = (rx * sy - ry * sx) / denom
        if t < -1e-9 or t > max_dist:
            continue

        u = (rx * dy - ry * dx) / denom
        if u < -u_tol or u > 1.0 + u_tol:
            continue

        if t < 0.0:
            t = 0.0

        if i == ignore_wall_idx and t < eps:
            continue

        if t < best_t:
            seg_len = math.hypot(sx, sy)
            if seg_len <= 1e-12:
                continue
            nx = -sy / seg_len
            ny = sx / seg_len
            if nx * dx + ny * dy > 0.0:
                nx = -nx
                ny = -ny

            hit = True
            best_t = t
            best_nx = nx
            best_ny = ny
            best_idx = i

    if not hit:
        return False, max_dist, 0.0, 0.0, -1
    return True, best_t, best_nx, best_ny, best_idx


@njit(cache=True)
def segment_circle_hit(
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    seg_len: float,
    cx: float,
    cy: float,
    radius: float,
) -> tuple[bool, float, float]:
    """Analytical intersection of unit-direction segment [0, seg_len] with circle (cx, cy, radius)."""
    if seg_len < 0.0:
        return False, 0.0, 0.0

    fx = x0 - cx
    fy = y0 - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - c
    if disc < 0.0:
        return False, 0.0, 0.0

    sqrt_disc = math.sqrt(disc)
    t1 = -b - sqrt_disc
    t2 = -b + sqrt_disc

    if t2 < 0.0 or t1 > seg_len:
        return False, 0.0, 0.0

    t_enter = t1 if t1 > 0.0 else 0.0
    t_exit = t2 if t2 < seg_len else seg_len
    if t_exit < t_enter:
        return False, 0.0, 0.0
    return True, t_enter, t_exit


@njit(cache=True)
def sweep_spawn_muzzle(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    barrel_length: float,
    walls: np.ndarray,
    max_bounces: int = 8,
    eps: float = 1e-6,
    bounce_push_eps: float = 1e-4,
) -> tuple[float, float, float, float, int]:
    """Sweep bullet spawn from tank center to barrel tip, reflecting off walls if pressed close."""
    px = ox
    py = oy
    rdx = dx
    rdy = dy
    remaining = barrel_length
    ignore_idx = -1

    for _ in range(max_bounces):
        if remaining <= eps:
            break
        hit, wall_t, nx, ny, wall_idx = ray_nearest_wall(
            px, py, rdx, rdy, remaining, walls, ignore_idx, eps
        )
        if not hit:
            px += rdx * remaining
            py += rdy * remaining
            remaining = 0.0
            break

        if wall_t > bounce_push_eps:
            move_dist = wall_t - bounce_push_eps
            px += rdx * move_dist
            py += rdy * move_dist
            remaining -= wall_t
        else:
            px += rdx * wall_t + nx * bounce_push_eps
            py += rdy * wall_t + ny * bounce_push_eps
            remaining -= wall_t

        dot = rdx * nx + rdy * ny
        rdx = rdx - 2.0 * dot * nx
        rdy = rdy - 2.0 * dot * ny
        norm = math.hypot(rdx, rdy)
        if norm > 1e-12:
            rdx /= norm
            rdy /= norm
        ignore_idx = wall_idx

    return px, py, rdx, rdy, ignore_idx


@njit(cache=True)
def advance_bullet_step(
    bx: float,
    by: float,
    vx: float,
    vy: float,
    age: float,
    owner_id: int,
    dt: float,
    walls: np.ndarray,
    tank_xs: np.ndarray,
    tank_ys: np.ndarray,
    tank_alives: np.ndarray,
    hit_radius: float,
    self_immunity_time: float,
    max_bounces_per_step: int = 12,
    eps: float = 1e-6,
    bounce_push_eps: float = 1e-4,
) -> tuple[int, float, float, float, float, float, int]:
    """Advance one bullet across dt using continuous swept ray-wall & ray-circle checks.

    Returns: (hit_tank_id, new_x, new_y, new_vx, new_vy, new_age, bounces_this_step)
    """
    speed = math.hypot(vx, vy)
    if speed <= eps or dt <= 0.0:
        return -1, bx, by, vx, vy, age + dt, 0

    dx = vx / speed
    dy = vy / speed
    px = bx
    py = by
    remaining_dist = speed * dt
    time_cursor = age
    bounces = 0
    ignore_wall_idx = -1
    n_tanks = tank_xs.shape[0]

    for _ in range(max_bounces_per_step + 1):
        if remaining_dist <= 1e-9:
            break

        hit_wall, wall_t, nx, ny, wall_idx = ray_nearest_wall(
            px, py, dx, dy, remaining_dist, walls, ignore_wall_idx, eps
        )
        substep_len = wall_t if hit_wall else remaining_dist

        best_tank_id = -1
        best_tank_t = substep_len + 1.0

        for tid in range(n_tanks):
            if not tank_alives[tid]:
                continue
            hit_c, t_enter, t_exit = segment_circle_hit(
                px, py, dx, dy, substep_len, tank_xs[tid], tank_ys[tid], hit_radius
            )
            if not hit_c:
                continue

            if tid == owner_id:
                time_at_exit = time_cursor + t_exit / speed
                if time_at_exit < self_immunity_time:
                    continue
                min_dist_immunity = (self_immunity_time - time_cursor) * speed
                if min_dist_immunity < 0.0:
                    min_dist_immunity = 0.0
                effective_t = t_enter if t_enter >= min_dist_immunity else min_dist_immunity
                if effective_t > t_exit + 1e-9:
                    continue
            else:
                effective_t = t_enter

            if effective_t < best_tank_t:
                best_tank_t = effective_t
                best_tank_id = tid

        if best_tank_id >= 0:
            px += dx * best_tank_t
            py += dy * best_tank_t
            new_age = time_cursor + best_tank_t / speed
            return best_tank_id, px, py, dx * speed, dy * speed, new_age, bounces

        if not hit_wall:
            px += dx * remaining_dist
            py += dy * remaining_dist
            time_cursor += remaining_dist / speed
            remaining_dist = 0.0
            break

        if wall_t > bounce_push_eps:
            move_dist = wall_t - bounce_push_eps
            px += dx * move_dist
            py += dy * move_dist
            time_cursor += move_dist / speed
            remaining_dist -= move_dist
        else:
            px += dx * wall_t + nx * bounce_push_eps
            py += dy * wall_t + ny * bounce_push_eps
            time_cursor += wall_t / speed
            remaining_dist -= wall_t
            if remaining_dist < 0.0:
                remaining_dist = 0.0

        dot = dx * nx + dy * ny
        dx = dx - 2.0 * dot * nx
        dy = dy - 2.0 * dot * ny
        norm = math.hypot(dx, dy)
        if norm > 1e-12:
            dx /= norm
            dy /= norm

        bounces += 1
        ignore_wall_idx = wall_idx

        if bounces >= max_bounces_per_step:
            break

    return -1, px, py, dx * speed, dy * speed, age + dt, bounces


@njit(cache=True)
def cast_wall_rays(
    ox: float,
    oy: float,
    base_angle: float,
    num_rays: int,
    max_dist: float,
    walls: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Cast evenly spaced wall distance rays around base_angle."""
    dists = np.empty(num_rays, dtype=np.float64)
    step_angle = TWO_PI / float(num_rays)
    for i in range(num_rays):
        ang = base_angle + float(i) * step_angle
        dx = math.cos(ang)
        dy = math.sin(ang)
        hit, t, _, _, _ = ray_nearest_wall(ox, oy, dx, dy, max_dist, walls, -1, eps)
        dists[i] = t if hit else max_dist
    return dists


@njit(cache=True)
def cast_bounce_ray(
    ox: float,
    oy: float,
    angle: float,
    walls: np.ndarray,
    self_x: float,
    self_y: float,
    enemy_x: float,
    enemy_y: float,
    enemy_alive: bool,
    hit_radius: float,
    max_bounces: int = 3,
    max_dist: float = 1000.0,
    min_self_hit_dist: float = 0.0,
    eps: float = 1e-6,
    bounce_push_eps: float = 1e-4,
) -> tuple[int, int, float, int]:
    """Cast a ray with up to max_bounces wall reflections.

    Returns: (hit_enemy, hit_self, total_dist, num_bounces)
    """
    px = ox
    py = oy
    dx = math.cos(angle)
    dy = math.sin(angle)
    total_dist = 0.0
    bounces = 0
    ignore_wall_idx = -1

    while total_dist < max_dist - 1e-9:
        remaining = max_dist - total_dist
        hit_wall, wall_t, nx, ny, wall_idx = ray_nearest_wall(
            px, py, dx, dy, remaining, walls, ignore_wall_idx, eps
        )
        seg_len = wall_t if hit_wall else remaining

        enemy_t = seg_len + 1.0
        enemy_hit = False
        if enemy_alive:
            e_hit, e_enter, _ = segment_circle_hit(
                px, py, dx, dy, seg_len, enemy_x, enemy_y, hit_radius
            )
            if e_hit:
                enemy_hit = True
                enemy_t = e_enter

        self_t = seg_len + 1.0
        self_hit = False
        if bounces >= 1:
            s_hit, s_enter, s_exit = segment_circle_hit(
                px, py, dx, dy, seg_len, self_x, self_y, hit_radius
            )
            if s_hit and total_dist + s_exit >= min_self_hit_dist:
                need_dist = min_self_hit_dist - total_dist
                eff_s = s_enter if s_enter >= need_dist else need_dist
                if eff_s <= s_exit + 1e-9:
                    self_hit = True
                    self_t = eff_s

        if enemy_hit and (not self_hit or enemy_t <= self_t):
            return 1, 0, total_dist + enemy_t, bounces
        if self_hit:
            return 0, 1, total_dist + self_t, bounces

        if not hit_wall or bounces >= max_bounces:
            total_dist += seg_len
            break

        if wall_t > bounce_push_eps:
            move_dist = wall_t - bounce_push_eps
            px += dx * move_dist
            py += dy * move_dist
            total_dist += move_dist
        else:
            px += dx * wall_t + nx * bounce_push_eps
            py += dy * wall_t + ny * bounce_push_eps
            total_dist += wall_t

        dot = dx * nx + dy * ny
        dx = dx - 2.0 * dot * nx
        dy = dy - 2.0 * dot * ny
        norm = math.hypot(dx, dy)
        if norm > 1e-12:
            dx /= norm
            dy /= norm

        bounces += 1
        ignore_wall_idx = wall_idx

    return 0, 0, total_dist, bounces


@njit(cache=True)
def scan_best_bounce_shot(
    self_x: float,
    self_y: float,
    self_angle: float,
    enemy_x: float,
    enemy_y: float,
    enemy_alive: bool,
    barrel_length: float,
    hit_radius: float,
    min_self_dist: float,
    max_bounces: int,
    max_dist: float,
    max_shot_dist: float,
    scan_angles_rad: np.ndarray,
    walls: np.ndarray,
    eps: float = 1e-6,
    bounce_push_eps: float = 1e-4,
) -> tuple[int, float, float, int]:
    """Scan candidate angles + direct enemy angle; return (found, rel_rad, dist, bounces)."""
    if not enemy_alive:
        return 0, 0.0, max_dist, max_bounces

    direct_rel = ((math.atan2(enemy_y - self_y, enemy_x - self_x) - self_angle + math.pi) % TWO_PI) - math.pi
    n_scan = scan_angles_rad.shape[0]

    found = 0
    best_bounces = 999
    best_dist = 1e18
    best_abs_rel = 1e18
    best_rel = 0.0

    for idx in range(n_scan + 1):
        rel_rad = scan_angles_rad[idx] if idx < n_scan else direct_rel
        ray_angle = self_angle + rel_rad
        dx = math.cos(ray_angle)
        dy = math.sin(ray_angle)

        mx, my, mdx, mdy, _ = sweep_spawn_muzzle(
            self_x, self_y, dx, dy, barrel_length, walls, 8, eps, bounce_push_eps
        )
        effective_angle = math.atan2(mdy, mdx)
        hit_e, hit_s, dist, bounces = cast_bounce_ray(
            mx,
            my,
            effective_angle,
            walls,
            self_x,
            self_y,
            enemy_x,
            enemy_y,
            enemy_alive,
            hit_radius,
            max_bounces,
            max_dist,
            min_self_dist,
            eps,
            bounce_push_eps,
        )
        if hit_e == 1 and hit_s == 0 and bounces <= 2 and dist < max_shot_dist:
            abs_rel = abs(rel_rad)
            is_better = False
            if bounces < best_bounces:
                is_better = True
            elif bounces == best_bounces:
                if dist < best_dist:
                    is_better = True
                elif dist == best_dist and abs_rel < best_abs_rel:
                    is_better = True
            if is_better:
                found = 1
                best_bounces = bounces
                best_dist = dist
                best_abs_rel = abs_rel
                best_rel = rel_rad

    if found == 0:
        return 0, 0.0, max_dist, max_bounces
    return 1, best_rel, best_dist, best_bounces


@njit(cache=True)
def compute_predictive_dodge_vector(
    self_x: float,
    self_y: float,
    tank_radius: float,
    hit_radius: float,
    self_immunity_time: float,
    self_tank_id: int,
    b_xs: np.ndarray,
    b_ys: np.ndarray,
    b_vxs: np.ndarray,
    b_vys: np.ndarray,
    b_ages: np.ndarray,
    b_bounces: np.ndarray,
    b_owners: np.ndarray,
    walls: np.ndarray,
    eps: float = 1e-6,
    bounce_push_eps: float = 1e-4,
) -> tuple[float, float, float]:
    """Simulate bullets up to 0.95s across 2 wall bounces and compute escape vector.

    Returns: (urgency in [0, 1], unit_escape_x, unit_escape_y)
    """
    horizon = 0.90
    danger_radius = hit_radius + 18.0
    n_bullets = b_xs.shape[0]
    dodge_x = 0.0
    dodge_y = 0.0
    total_threat = 0.0

    for i in range(n_bullets):
        vx = b_vxs[i]
        vy = b_vys[i]
        speed = math.hypot(vx, vy)
        if speed <= eps:
            continue

        px = b_xs[i]
        py = b_ys[i]
        dx = vx / speed
        dy = vy / speed
        rem_dist = speed * horizon
        time_cursor = 0.0
        cur_age = b_ages[i]
        sim_bounces = b_bounces[i]
        owner = b_owners[i]
        ignore_idx = -1

        for seg_step in range(3):
            if rem_dist <= 1e-6:
                break
            hit_w, wall_t, nx, ny, wall_idx = ray_nearest_wall(
                px, py, dx, dy, rem_dist, walls, ignore_idx, eps
            )
            seg_len = wall_t if hit_w else rem_dist

            rx = px - self_x
            ry = py - self_y
            s_proj = -(rx * dx + ry * dy)
            if s_proj < 0.0:
                s_cpa = 0.0
            elif s_proj > seg_len:
                s_cpa = seg_len
            else:
                s_cpa = s_proj

            immune_seg = (
                owner == self_tank_id
                and sim_bounces == 0
                and (cur_age + s_cpa / speed) < self_immunity_time
            )
            if not immune_seg:
                cx = rx + dx * s_cpa
                cy = ry + dy * s_cpa
                cpa_dist = math.hypot(cx, cy)
                time_to_cpa = time_cursor + s_cpa / speed

                if cpa_dist < danger_radius:
                    if cpa_dist > 1e-3:
                        ex = -cx / cpa_dist
                        ey = -cy / cpa_dist
                    else:
                        h1, t1, _, _, _ = ray_nearest_wall(
                            self_x, self_y, -dy, dx, tank_radius + 35.0, walls, -1, eps
                        )
                        h2, t2, _, _, _ = ray_nearest_wall(
                            self_x, self_y, dy, -dx, tank_radius + 35.0, walls, -1, eps
                        )
                        c1 = t1 if h1 else (tank_radius + 35.0)
                        c2 = t2 if h2 else (tank_radius + 35.0)
                        if c1 >= c2:
                            ex = -dy
                            ey = dx
                        else:
                            ex = dy
                            ey = -dx

                    bounce_scale = 1.0 if seg_step == 0 else 0.85
                    w = bounce_scale / ((time_to_cpa + 0.06) * (cpa_dist + 3.0))
                    dodge_x += ex * w
                    dodge_y += ey * w
                    total_threat += w
                    break

            if not hit_w:
                break

            if wall_t > bounce_push_eps:
                move_dist = wall_t - bounce_push_eps
                px += dx * move_dist
                py += dy * move_dist
                time_cursor += move_dist / speed
                cur_age += move_dist / speed
                rem_dist -= move_dist
            else:
                px += dx * wall_t + nx * bounce_push_eps
                py += dy * wall_t + ny * bounce_push_eps
                time_cursor += wall_t / speed
                cur_age += wall_t / speed
                rem_dist -= wall_t

            dot = dx * nx + dy * ny
            dx = dx - 2.0 * dot * nx
            dy = dy - 2.0 * dot * ny
            norm = math.hypot(dx, dy)
            if norm > 1e-12:
                dx /= norm
                dy /= norm
            sim_bounces += 1
            ignore_idx = wall_idx

    if total_threat > 0.0:
        for k in range(8):
            ang = float(k) * TWO_PI / 8.0
            wx = math.cos(ang)
            wy = math.sin(ang)
            hit_w, wall_t, _, _, _ = ray_nearest_wall(
                self_x, self_y, wx, wy, tank_radius + 12.0, walls, -1, eps
            )
            if hit_w and wall_t < tank_radius + 12.0:
                gap = wall_t - tank_radius + 2.0
                if gap < 1.0:
                    gap = 1.0
                w_push = 0.025 / gap
                dodge_x -= wx * w_push
                dodge_y -= wy * w_push

    mag = math.hypot(dodge_x, dodge_y)
    if mag <= 1e-9 or total_threat <= 0.0:
        return 0.0, 0.0, 0.0
    urgency = total_threat * 8.0
    if urgency > 1.0:
        urgency = 1.0
    return urgency, dodge_x / mag, dodge_y / mag


@njit(cache=True)
def compute_bullet_bounce_threat(
    bx: float,
    by: float,
    bvx: float,
    bvy: float,
    b_age: float,
    b_owner: int,
    b_bounces: int,
    self_x: float,
    self_y: float,
    self_tank_id: int,
    self_alive: bool,
    hit_radius: float,
    self_immunity_time: float,
    walls: np.ndarray,
    lookahead_time: float = 2.0,
    eps: float = 1e-6,
    bounce_push_eps: float = 1e-4,
) -> tuple[float, float]:
    """Predict closest approach of one bullet across 0-2 bounces.

    Returns: (threat_intensity in [0, 1], normalized_time_to_threat in [0, 1])
    """
    if not self_alive:
        return 0.0, 1.0
    speed = math.hypot(bvx, bvy)
    if speed <= eps or lookahead_time <= 0.0:
        return 0.0, 1.0

    danger_radius = hit_radius + 32.0
    px = bx
    py = by
    dx = bvx / speed
    dy = bvy / speed
    rem_dist = speed * lookahead_time
    time_cursor = 0.0
    cur_age = b_age
    sim_bounces = b_bounces
    ignore_idx = -1

    best_cpa = 1e18
    best_time = lookahead_time

    for _ in range(3):
        if rem_dist <= 1e-6:
            break
        hit_w, wall_t, nx, ny, wall_idx = ray_nearest_wall(
            px, py, dx, dy, rem_dist, walls, ignore_idx, eps
        )
        seg_len = wall_t if hit_w else rem_dist

        rx = px - self_x
        ry = py - self_y
        s_proj = -(rx * dx + ry * dy)
        if s_proj < 0.0:
            s_cpa = 0.0
        elif s_proj > seg_len:
            s_cpa = seg_len
        else:
            s_cpa = s_proj

        immune_seg = (
            b_owner == self_tank_id
            and sim_bounces == 0
            and (cur_age + s_cpa / speed) < self_immunity_time
        )
        if not immune_seg:
            cpa_dist = math.hypot(rx + dx * s_cpa, ry + dy * s_cpa)
            t_cpa = time_cursor + s_cpa / speed
            if cpa_dist < best_cpa:
                best_cpa = cpa_dist
                best_time = t_cpa

        if not hit_w:
            break

        if wall_t > bounce_push_eps:
            move_dist = wall_t - bounce_push_eps
            px += dx * move_dist
            py += dy * move_dist
            time_cursor += move_dist / speed
            cur_age += move_dist / speed
            rem_dist -= move_dist
        else:
            px += dx * wall_t + nx * bounce_push_eps
            py += dy * wall_t + ny * bounce_push_eps
            time_cursor += wall_t / speed
            cur_age += wall_t / speed
            rem_dist -= wall_t

        dot = dx * nx + dy * ny
        dx = dx - 2.0 * dot * nx
        dy = dy - 2.0 * dot * ny
        norm = math.hypot(dx, dy)
        if norm > 1e-12:
            dx /= norm
            dy /= norm
        sim_bounces += 1
        ignore_idx = wall_idx

    if best_cpa >= danger_radius:
        return 0.0, 1.0

    threat = 1.0 - best_cpa / danger_radius
    if threat < 0.0:
        threat = 0.0
    elif threat > 1.0:
        threat = 1.0

    t_norm = best_time / lookahead_time
    if t_norm < 0.0:
        t_norm = 0.0
    elif t_norm > 1.0:
        t_norm = 1.0
    return threat, t_norm


@njit(cache=True)
def scan_laika_aim(
    self_x: float,
    self_y: float,
    self_angle: float,
    enemy_x: float,
    enemy_y: float,
    enemy_vx: float,
    enemy_vy: float,
    enemy_alive: bool,
    tank_radius: float,
    barrel_length: float,
    hit_radius: float,
    bullet_speed: float,
    min_self_dist: float,
    max_bounces: int,
    max_dist: float,
    max_shot_dist: float,
    scan_angles_rad: np.ndarray,
    walls: np.ndarray,
    eps: float = 1e-6,
    bounce_push_eps: float = 1e-4,
) -> tuple[int, float, float, int]:
    """360-deg Laika aim scanner with lead targeting & +/-4.5 deg self-safety guard."""
    if not enemy_alive:
        return 0, 0.0, max_dist, max_bounces

    direct_rel = ((math.atan2(enemy_y - self_y, enemy_x - self_x) - self_angle + math.pi) % TWO_PI) - math.pi

    # Wall-clamped lead target for moving enemy
    ed_dist = math.hypot(enemy_x - self_x, enemy_y - self_y)
    t_flight = ed_dist / max(1e-6, bullet_speed)
    if t_flight > 0.65:
        t_flight = 0.65
    t_lead = t_flight * 0.75
    lead_dx = enemy_vx * t_lead
    lead_dy = enemy_vy * t_lead
    lead_step = math.hypot(lead_dx, lead_dy)
    lx = enemy_x + lead_dx
    ly = enemy_y + lead_dy
    if lead_step > 1e-6:
        hw, wt, _, _, _ = ray_nearest_wall(
            enemy_x, enemy_y, lead_dx / lead_step, lead_dy / lead_step, lead_step + tank_radius, walls, -1, eps
        )
        if hw:
            safe_move = wt - tank_radius
            if safe_move < 0.0:
                safe_move = 0.0
            if safe_move < lead_step:
                lx = enemy_x + (lead_dx / lead_step) * safe_move
                ly = enemy_y + (lead_dy / lead_step) * safe_move
    lead_rel = ((math.atan2(ly - self_y, lx - self_x) - self_angle + math.pi) % TWO_PI) - math.pi

    n_scan = scan_angles_rad.shape[0]
    guard_rad = 0.06981317007977318  # 4.0 deg
    moving_fast = math.hypot(enemy_vx, enemy_vy) > 10.0

    found = 0
    best_cost = 1e18
    best_rel = 0.0
    best_dist = max_dist
    best_bounces = max_bounces

    for idx in range(n_scan + 2):
        if idx < n_scan:
            rel_rad = scan_angles_rad[idx]
            tx = enemy_x
            ty = enemy_y
            lead_only = False
        elif idx == n_scan:
            rel_rad = direct_rel
            tx = enemy_x
            ty = enemy_y
            lead_only = False
        else:
            if not moving_fast:
                continue
            rel_rad = lead_rel
            tx = lx
            ty = ly
            lead_only = True

        ray_angle = self_angle + rel_rad
        dx = math.cos(ray_angle)
        dy = math.sin(ray_angle)
        mx, my, mdx, mdy, _ = sweep_spawn_muzzle(
            self_x, self_y, dx, dy, barrel_length, walls, 8, eps, bounce_push_eps
        )
        eff_angle = math.atan2(mdy, mdx)
        hit_e, hit_s, dist, bounces = cast_bounce_ray(
            mx,
            my,
            eff_angle,
            walls,
            self_x,
            self_y,
            tx,
            ty,
            enemy_alive,
            hit_radius,
            max_bounces,
            max_dist,
            min_self_dist,
            eps,
            bounce_push_eps,
        )
        if hit_e != 1 or hit_s != 0 or bounces > 2 or dist >= max_shot_dist:
            continue
        if bounces >= 1 and abs(rel_rad) > 1.65:
            continue
        if lead_only and bounces > 0:
            continue

        # Front wall clearance check for bounce shots
        if bounces >= 1:
            hit_fw, fw_t, _, _, _ = ray_nearest_wall(
                self_x, self_y, dx, dy, tank_radius + 14.0, walls, -1, eps
            )
            if hit_fw and fw_t < tank_radius + 11.0:
                continue

        # +/- 4.0 deg self-hit safety guard for ALL candidate shots
        safe = True
        for sgn in (-1.0, 1.0):
            ga = ray_angle + sgn * guard_rad
            gdx = math.cos(ga)
            gdy = math.sin(ga)
            gmx, gmy, gmdx, gmdy, _ = sweep_spawn_muzzle(
                self_x, self_y, gdx, gdy, barrel_length, walls, 8, eps, bounce_push_eps
            )
            _, g_self, _, _ = cast_bounce_ray(
                gmx,
                gmy,
                math.atan2(gmdy, gmdx),
                walls,
                self_x,
                self_y,
                enemy_x,
                enemy_y,
                enemy_alive,
                hit_radius,
                max_bounces,
                max_dist,
                min_self_dist,
                eps,
                bounce_push_eps,
            )
            if g_self == 1:
                safe = False
                break
        if not safe:
            continue

        cost = float(bounces) * 1000.0 + dist + abs(rel_rad) * 25.0
        if lead_only:
            cost -= 15.0

        if cost < best_cost:
            found = 1
            best_cost = cost
            best_rel = rel_rad
            best_dist = dist
            best_bounces = bounces

    if found == 0:
        return 0, 0.0, max_dist, max_bounces
    return 1, best_rel, best_dist, best_bounces


@dataclass
class Tank:
    """State of a single tank."""

    tank_id: int
    x: float
    y: float
    angle: float
    alive: bool = True
    fire_cooldown_timer: float = 0.0
    active_bullets: int = 0
    vx: float = 0.0
    vy: float = 0.0
    last_move: int = 1
    last_turn: int = 1
    last_fire: int = 0


@dataclass
class Bullet:
    """State of a single projectile."""

    owner_id: int
    x: float
    y: float
    vx: float
    vy: float
    age: float = 0.0
    bounces: int = 0


class PhysicsWorld:
    """Fixed-timestep 2D simulation world for 1v1 Tank Trouble."""

    def __init__(self, maze: Maze, config: dict[str, Any] | None = None) -> None:
        self.maze = maze
        self.config = config if config is not None else load_config()

        sim_cfg = self.config["simulation"]
        tank_cfg = self.config["tank"]
        bullet_cfg = self.config["bullet"]
        sensor_cfg = self.config["sensors"]
        phys_cfg = self.config["physics"]

        self.dt = float(sim_cfg["dt"])
        self.tank_radius = float(tank_cfg["radius"])
        self.barrel_length = float(tank_cfg["barrel_length"])
        self.forward_speed = float(tank_cfg["forward_speed"])
        self.backward_speed = float(tank_cfg["backward_speed"])
        self.turn_speed = float(tank_cfg["turn_speed"])
        self.fire_cooldown = float(tank_cfg["fire_cooldown"])
        self.max_bullets = int(tank_cfg["max_bullets"])

        self.bullet_radius = float(bullet_cfg["radius"])
        self.bullet_speed = float(bullet_cfg["speed"])
        self.bullet_lifetime = float(bullet_cfg["lifetime"])
        self.self_immunity_time = float(bullet_cfg["self_immunity_time"])
        self.max_bounces_per_step = int(bullet_cfg.get("max_bounces_per_step", 12))

        self.wall_ray_count = int(sensor_cfg["wall_ray_count"])
        self.wall_ray_max_dist = float(sensor_cfg["wall_ray_max_dist"])
        self.bounce_ray_max_bounces = int(sensor_cfg["bounce_ray_max_bounces"])
        self.bounce_ray_max_dist = float(sensor_cfg["bounce_ray_max_dist"])

        self.eps = float(phys_cfg.get("eps", 1e-6))
        self.bounce_push_eps = float(phys_cfg.get("bounce_push_eps", 1e-4))
        self.collision_iterations = int(phys_cfg.get("collision_iterations", 4))

        self.hit_radius = self.tank_radius + self.bullet_radius

        self.tanks: list[Tank] = []
        self.bullets: list[Bullet] = []
        self.step_count: int = 0
        self.time: float = 0.0

        self.reset_default_tanks()

    def reset_default_tanks(self) -> None:
        """Place tank 0 at top-left cell center and tank 1 at bottom-right cell center."""
        x0, y0 = self.maze.cell_center(0, 0)
        x1, y1 = self.maze.cell_center(self.maze.rows - 1, self.maze.cols - 1)
        self.set_tanks(
            [
                Tank(tank_id=0, x=x0, y=y0, angle=0.0),
                Tank(tank_id=1, x=x1, y=y1, angle=math.pi),
            ]
        )

    def set_tanks(self, tanks: Sequence[Tank]) -> None:
        """Reset world state with explicit tank placements."""
        self.tanks = [
            Tank(
                tank_id=t.tank_id,
                x=float(t.x),
                y=float(t.y),
                angle=wrap_angle(float(t.angle)),
                alive=bool(t.alive),
                fire_cooldown_timer=float(t.fire_cooldown_timer),
                active_bullets=int(t.active_bullets),
                vx=float(getattr(t, "vx", 0.0)),
                vy=float(getattr(t, "vy", 0.0)),
                last_move=int(getattr(t, "last_move", 1)),
                last_turn=int(getattr(t, "last_turn", 1)),
                last_fire=int(getattr(t, "last_fire", 0)),
            )
            for t in tanks
        ]
        self.bullets = []
        self.step_count = 0
        self.time = 0.0

    def _sync_active_bullet_counts(self) -> None:
        for tank in self.tanks:
            tank.active_bullets = 0
        for b in self.bullets:
            if 0 <= b.owner_id < len(self.tanks):
                self.tanks[b.owner_id].active_bullets += 1

    def _resolve_tank_tank_collision(self) -> None:
        if len(self.tanks) < 2:
            return
        min_dist = 2.0 * self.tank_radius
        min_dist_sq = min_dist * min_dist
        for i in range(len(self.tanks)):
            ti = self.tanks[i]
            if not ti.alive:
                continue
            for j in range(i + 1, len(self.tanks)):
                tj = self.tanks[j]
                if not tj.alive:
                    continue
                dx = tj.x - ti.x
                dy = tj.y - ti.y
                dist_sq = dx * dx + dy * dy
                if dist_sq < min_dist_sq:
                    if dist_sq > self.eps * self.eps:
                        dist = math.sqrt(dist_sq)
                        overlap = 0.5 * (min_dist - dist)
                        nx = dx / dist
                        ny = dy / dist
                    else:
                        overlap = 0.5 * min_dist
                        nx = 1.0
                        ny = 0.0
                    ti.x -= nx * overlap
                    ti.y -= ny * overlap
                    tj.x += nx * overlap
                    tj.y += ny * overlap

    def _try_fire_tank(self, tank: Tank) -> tuple[bool, int | None]:
        """Attempt to fire a bullet from tank. Returns (fired, point_blank_hit_tank_id)."""
        if not tank.alive:
            return False, None
        if tank.fire_cooldown_timer > 1e-9:
            return False, None
        if tank.active_bullets >= self.max_bullets:
            return False, None

        dir_x = math.cos(tank.angle)
        dir_y = math.sin(tank.angle)

        # Check enemy hit along barrel sweep before placing bullet at muzzle tip
        px = tank.x
        py = tank.y
        rdx = dir_x
        rdy = dir_y
        remaining = self.barrel_length
        ignore_idx = -1
        for _ in range(8):
            if remaining <= self.eps:
                break
            hit_w, wall_t, nx, ny, wall_idx = ray_nearest_wall(
                px, py, rdx, rdy, remaining, self.maze.segments, ignore_idx, self.eps
            )
            seg_len = wall_t if hit_w else remaining

            best_enemy = None
            best_t = seg_len + 1.0
            for other in self.tanks:
                if other.tank_id == tank.tank_id or not other.alive:
                    continue
                hit_c, t_enter, _ = segment_circle_hit(
                    px, py, rdx, rdy, seg_len, other.x, other.y, self.hit_radius
                )
                if hit_c and t_enter < best_t:
                    best_t = t_enter
                    best_enemy = other.tank_id

            if best_enemy is not None:
                tank.fire_cooldown_timer = self.fire_cooldown
                return True, best_enemy

            if not hit_w:
                break
            if wall_t > self.bounce_push_eps:
                move_dist = wall_t - self.bounce_push_eps
                px += rdx * move_dist
                py += rdy * move_dist
                remaining -= move_dist
            else:
                px += rdx * wall_t + nx * self.bounce_push_eps
                py += rdy * wall_t + ny * self.bounce_push_eps
                remaining -= wall_t
            dot = rdx * nx + rdy * ny
            rdx = rdx - 2.0 * dot * nx
            rdy = rdy - 2.0 * dot * ny
            norm = math.hypot(rdx, rdy)
            if norm > 1e-12:
                rdx /= norm
                rdy /= norm
            ignore_idx = wall_idx

        mx, my, mdx, mdy, _ = sweep_spawn_muzzle(
            tank.x,
            tank.y,
            dir_x,
            dir_y,
            self.barrel_length,
            self.maze.segments,
            8,
            self.eps,
            self.bounce_push_eps,
        )
        self.bullets.append(
            Bullet(
                owner_id=tank.tank_id,
                x=mx,
                y=my,
                vx=mdx * self.bullet_speed,
                vy=mdy * self.bullet_speed,
                age=0.0,
                bounces=0,
            )
        )
        tank.fire_cooldown_timer = self.fire_cooldown
        tank.active_bullets += 1
        return True, None

    def step(self, actions: Sequence[Sequence[int]]) -> dict[str, Any]:
        """Advance simulation by one fixed step dt.

        actions: sequence of [move, turn, fire] per tank where:
          move: 0=backward, 1=stop, 2=forward
          turn: 0=left(-), 1=keep, 2=right(+)
          fire: 0=no, 1=yes
        """
        if len(actions) != len(self.tanks):
            raise ValueError(f"Expected {len(self.tanks)} actions, got {len(actions)}")

        walls = self.maze.segments
        dt = self.dt
        prev_xs = [t.x for t in self.tanks]
        prev_ys = [t.y for t in self.tanks]

        # 1. Update cooldowns, tank movement and rotation
        for idx, tank in enumerate(self.tanks):
            if tank.fire_cooldown_timer > 0.0:
                tank.fire_cooldown_timer = max(0.0, tank.fire_cooldown_timer - dt)

            if not tank.alive:
                continue

            move_act, turn_act, fire_act = int(actions[idx][0]), int(actions[idx][1]), int(actions[idx][2])
            tank.last_move = move_act
            tank.last_turn = turn_act
            tank.last_fire = fire_act
            if turn_act == 0:
                tank.angle = wrap_angle(tank.angle - self.turn_speed * dt)
            elif turn_act == 2:
                tank.angle = wrap_angle(tank.angle + self.turn_speed * dt)

            speed = 0.0
            if move_act == 2:
                speed = self.forward_speed
            elif move_act == 0:
                speed = -self.backward_speed

            if speed != 0.0:
                tank.x += math.cos(tank.angle) * speed * dt
                tank.y += math.sin(tank.angle) * speed * dt

        # 2. Resolve tank-tank and tank-wall collisions
        self._resolve_tank_tank_collision()
        max_x = self.maze.width - self.tank_radius
        max_y = self.maze.height - self.tank_radius
        for idx, tank in enumerate(self.tanks):
            if not tank.alive:
                tank.vx = 0.0
                tank.vy = 0.0
                continue
            tx, ty = resolve_circle_walls(
                tank.x,
                tank.y,
                self.tank_radius,
                walls,
                self.collision_iterations,
                self.eps,
            )
            tank.x = max(self.tank_radius, min(max_x, tx))
            tank.y = max(self.tank_radius, min(max_y, ty))
            tank.vx = (tank.x - prev_xs[idx]) / dt
            tank.vy = (tank.y - prev_ys[idx]) / dt

        # 3. Advance existing bullets continuously (using current tick tank positions)
        tank_xs = np.array([t.x for t in self.tanks], dtype=np.float64)
        tank_ys = np.array([t.y for t in self.tanks], dtype=np.float64)
        tank_alives = np.array([t.alive for t in self.tanks], dtype=np.bool_)

        hits: list[tuple[int, int]] = []  # (killer_id, victim_id)
        hit_bounces: list[int] = []
        surviving_bullets: list[Bullet] = []

        for bullet in self.bullets:
            hit_tid, nx, ny, nvx, nvy, new_age, bounces = advance_bullet_step(
                bullet.x,
                bullet.y,
                bullet.vx,
                bullet.vy,
                bullet.age,
                bullet.owner_id,
                dt,
                walls,
                tank_xs,
                tank_ys,
                tank_alives,
                self.hit_radius,
                self.self_immunity_time,
                self.max_bounces_per_step,
                self.eps,
                self.bounce_push_eps,
            )

            if hit_tid >= 0:
                if new_age <= self.bullet_lifetime + 1e-9:
                    hits.append((bullet.owner_id, int(hit_tid)))
                    hit_bounces.append(int(bullet.bounces + bounces))
                continue

            if new_age >= self.bullet_lifetime - 1e-9:
                continue

            bullet.x = nx
            bullet.y = ny
            bullet.vx = nvx
            bullet.vy = nvy
            bullet.age = new_age
            bullet.bounces += bounces
            surviving_bullets.append(bullet)

        self.bullets = surviving_bullets

        # 4. Fire new bullets (only tanks alive before hit resolution can fire; apply simultaneous hits after)
        self._sync_active_bullet_counts()
        fired_by: list[int] = []
        for idx, tank in enumerate(self.tanks):
            if int(actions[idx][2]) == 1:
                did_fire, point_blank_victim = self._try_fire_tank(tank)
                if did_fire:
                    fired_by.append(tank.tank_id)
                if point_blank_victim is not None:
                    hits.append((tank.tank_id, point_blank_victim))
                    hit_bounces.append(0)

        # 5. Apply all hits simultaneously
        killed_ids: set[int] = set()
        for _, victim_id in hits:
            if 0 <= victim_id < len(self.tanks):
                self.tanks[victim_id].alive = False
                killed_ids.add(victim_id)

        self._sync_active_bullet_counts()
        self.step_count += 1
        self.time += dt

        return {
            "step": self.step_count,
            "time": self.time,
            "fired_by": fired_by,
            "hits": hits,
            "hit_bounces": hit_bounces,
            "killed_ids": sorted(killed_ids),
        }

    def cast_wall_rays_from_tank(self, tank_id: int) -> np.ndarray:
        """Cast 12 wall-distance rays around the specified tank."""
        tank = self.tanks[tank_id]
        return cast_wall_rays(
            tank.x,
            tank.y,
            tank.angle,
            self.wall_ray_count,
            self.wall_ray_max_dist,
            self.maze.segments,
            self.eps,
        )

    def cast_bounce_ray_from_tank(
        self,
        tank_id: int,
        rel_angle_rad: float = 0.0,
        hit_radius: float | None = None,
    ) -> tuple[int, int, float, int]:
        """Cast a bounce ray from the tank's muzzle tip along (tank.angle + rel_angle_rad)."""
        self_tank = self.tanks[tank_id]
        enemy_tank = self.tanks[1 - tank_id] if len(self.tanks) >= 2 else None
        ray_angle = self_tank.angle + rel_angle_rad
        dx = math.cos(ray_angle)
        dy = math.sin(ray_angle)

        mx, my, mdx, mdy, _ = sweep_spawn_muzzle(
            self_tank.x,
            self_tank.y,
            dx,
            dy,
            self.barrel_length,
            self.maze.segments,
            8,
            self.eps,
            self.bounce_push_eps,
        )
        effective_angle = math.atan2(mdy, mdx)
        r_hit = self.hit_radius if hit_radius is None else float(hit_radius)
        min_self_dist = self.self_immunity_time * self.bullet_speed

        return cast_bounce_ray(
            mx,
            my,
            effective_angle,
            self.maze.segments,
            self_tank.x,
            self_tank.y,
            enemy_tank.x if enemy_tank is not None else -1e9,
            enemy_tank.y if enemy_tank is not None else -1e9,
            bool(enemy_tank.alive) if enemy_tank is not None else False,
            r_hit,
            self.bounce_ray_max_bounces,
            self.bounce_ray_max_dist,
            min_self_dist,
            self.eps,
            self.bounce_push_eps,
        )

    def scan_best_bounce_shot_from_tank(
        self,
        tank_id: int,
        max_shot_dist: float = 520.0,
    ) -> tuple[int, float, float, int]:
        """Scan wide +/-90 deg angles + direct angle for safest direct/bank shot."""
        self_tank = self.tanks[tank_id]
        enemy_tank = self.tanks[1 - tank_id] if len(self.tanks) >= 2 else None
        min_self_dist = self.self_immunity_time * self.bullet_speed
        return scan_best_bounce_shot(
            self_tank.x,
            self_tank.y,
            self_tank.angle,
            enemy_tank.x if enemy_tank is not None else -1e9,
            enemy_tank.y if enemy_tank is not None else -1e9,
            bool(enemy_tank.alive) if enemy_tank is not None else False,
            self.barrel_length,
            self.hit_radius,
            min_self_dist,
            self.bounce_ray_max_bounces,
            self.bounce_ray_max_dist,
            float(max_shot_dist),
            WIDE_SCAN_ANGLES_RAD,
            self.maze.segments,
            self.eps,
            self.bounce_push_eps,
        )

    def compute_bullet_bounce_threat_from_tank(
        self,
        bullet: Bullet,
        tank_id: int,
        lookahead_time: float = 2.0,
    ) -> tuple[float, float]:
        """Compute 0-2 bounce closest-approach threat for one bullet relative to tank_id."""
        self_tank = self.tanks[tank_id]
        return compute_bullet_bounce_threat(
            bullet.x,
            bullet.y,
            bullet.vx,
            bullet.vy,
            bullet.age,
            bullet.owner_id,
            bullet.bounces,
            self_tank.x,
            self_tank.y,
            tank_id,
            self_tank.alive,
            self.hit_radius,
            self.self_immunity_time,
            self.maze.segments,
            float(lookahead_time),
            self.eps,
            self.bounce_push_eps,
        )

    def is_shot_safe_cone(
        self,
        tank_id: int,
        guard_rad: float = 0.06981317007977318,
    ) -> bool:
        """Return True if firing forward avoids close wall ricochet and +/-guard_rad self-hit."""
        self_tank = self.tanks[tank_id]
        if not self_tank.alive:
            return False
        dx = math.cos(self_tank.angle)
        dy = math.sin(self_tank.angle)
        hit_fw, fw_t, _, _, _ = ray_nearest_wall(
            self_tank.x,
            self_tank.y,
            dx,
            dy,
            self.tank_radius + 14.0,
            self.maze.segments,
            -1,
            self.eps,
        )
        if hit_fw and fw_t < self.tank_radius + 11.0:
            return False

        for rel in (0.0, -guard_rad, guard_rad):
            _, hit_s, _, _ = self.cast_bounce_ray_from_tank(tank_id, rel)
            if hit_s == 1:
                return False
        return True

    def compute_predictive_dodge_from_tank(self, tank_id: int) -> tuple[float, float, float]:
        """Compute 1-2 bounce predictive bullet escape vector (urgency, ux, uy)."""
        self_tank = self.tanks[tank_id]
        n_b = len(self.bullets)
        if n_b == 0:
            return 0.0, 0.0, 0.0
        b_xs = np.array([b.x for b in self.bullets], dtype=np.float64)
        b_ys = np.array([b.y for b in self.bullets], dtype=np.float64)
        b_vxs = np.array([b.vx for b in self.bullets], dtype=np.float64)
        b_vys = np.array([b.vy for b in self.bullets], dtype=np.float64)
        b_ages = np.array([b.age for b in self.bullets], dtype=np.float64)
        b_bounces = np.array([b.bounces for b in self.bullets], dtype=np.int64)
        b_owners = np.array([b.owner_id for b in self.bullets], dtype=np.int64)
        return compute_predictive_dodge_vector(
            self_tank.x,
            self_tank.y,
            self.tank_radius,
            self.hit_radius,
            self.self_immunity_time,
            tank_id,
            b_xs,
            b_ys,
            b_vxs,
            b_vys,
            b_ages,
            b_bounces,
            b_owners,
            self.maze.segments,
            self.eps,
            self.bounce_push_eps,
        )

    def compute_bullet_bounce_threat_from_tank(
        self,
        bullet: Bullet,
        tank_id: int,
        lookahead_time: float = 2.0,
    ) -> tuple[float, float]:
        """Compute 0-2 bounce closest-approach threat for one bullet relative to tank_id."""
        self_tank = self.tanks[tank_id]
        return compute_bullet_bounce_threat(
            bullet.x,
            bullet.y,
            bullet.vx,
            bullet.vy,
            bullet.age,
            bullet.owner_id,
            bullet.bounces,
            self_tank.x,
            self_tank.y,
            tank_id,
            self_tank.alive,
            self.hit_radius,
            self.self_immunity_time,
            self.maze.segments,
            float(lookahead_time),
            self.eps,
            self.bounce_push_eps,
        )

    def is_shot_safe_cone(
        self,
        tank_id: int,
        guard_rad: float = 0.06981317007977318,
    ) -> bool:
        """Return True if firing forward avoids close wall ricochet and +/-guard_rad self-hit."""
        self_tank = self.tanks[tank_id]
        if not self_tank.alive:
            return False
        dx = math.cos(self_tank.angle)
        dy = math.sin(self_tank.angle)
        hit_fw, fw_t, _, _, _ = ray_nearest_wall(
            self_tank.x,
            self_tank.y,
            dx,
            dy,
            self.tank_radius + 14.0,
            self.maze.segments,
            -1,
            self.eps,
        )
        if hit_fw and fw_t < self.tank_radius + 11.0:
            return False

        for rel in (0.0, -guard_rad, guard_rad):
            _, hit_s, _, _ = self.cast_bounce_ray_from_tank(tank_id, rel)
            if hit_s == 1:
                return False
        return True

    def scan_laika_aim_from_tank(
        self,
        tank_id: int,
        enemy_vx: float = 0.0,
        enemy_vy: float = 0.0,
        max_shot_dist: float = 620.0,
    ) -> tuple[int, float, float, int]:
        """Run 360-deg Laika aim scan with lead targeting & +/-4.5 deg safety guard."""
        self_tank = self.tanks[tank_id]
        enemy_tank = self.tanks[1 - tank_id] if len(self.tanks) >= 2 else None
        min_self_dist = self.self_immunity_time * self.bullet_speed
        return scan_laika_aim(
            self_tank.x,
            self_tank.y,
            self_tank.angle,
            enemy_tank.x if enemy_tank is not None else -1e9,
            enemy_tank.y if enemy_tank is not None else -1e9,
            float(enemy_vx),
            float(enemy_vy),
            bool(enemy_tank.alive) if enemy_tank is not None else False,
            self.tank_radius,
            self.barrel_length,
            self.hit_radius,
            self.bullet_speed,
            min_self_dist,
            self.bounce_ray_max_bounces,
            self.bounce_ray_max_dist,
            float(max_shot_dist),
            LAIKA_SCAN_ANGLES_RAD,
            self.maze.segments,
            self.eps,
            self.bounce_push_eps,
        )

    def compute_bullet_bounce_threat_from_tank(
        self,
        bullet: Bullet,
        tank_id: int,
        lookahead_time: float = 2.0,
    ) -> tuple[float, float]:
        """Compute 0-2 bounce closest-approach threat for one bullet relative to tank_id."""
        self_tank = self.tanks[tank_id]
        return compute_bullet_bounce_threat(
            bullet.x,
            bullet.y,
            bullet.vx,
            bullet.vy,
            bullet.age,
            bullet.owner_id,
            bullet.bounces,
            self_tank.x,
            self_tank.y,
            tank_id,
            self_tank.alive,
            self.hit_radius,
            self.self_immunity_time,
            self.maze.segments,
            float(lookahead_time),
            self.eps,
            self.bounce_push_eps,
        )

    def is_shot_safe_cone(
        self,
        tank_id: int,
        guard_rad: float = 0.06981317007977318,
    ) -> bool:
        """Return True if firing forward avoids close wall ricochet and +/-guard_rad self-hit."""
        self_tank = self.tanks[tank_id]
        if not self_tank.alive:
            return False
        dx = math.cos(self_tank.angle)
        dy = math.sin(self_tank.angle)
        hit_fw, fw_t, _, _, _ = ray_nearest_wall(
            self_tank.x,
            self_tank.y,
            dx,
            dy,
            self.tank_radius + 14.0,
            self.maze.segments,
            -1,
            self.eps,
        )
        if hit_fw and fw_t < self.tank_radius + 11.0:
            return False

        for rel in (0.0, -guard_rad, guard_rad):
            _, hit_s, _, _ = self.cast_bounce_ray_from_tank(tank_id, rel)
            if hit_s == 1:
                return False
        return True
