"""Gymnasium 1v1 environment and 58-dim ego-centric observation extractor for Tank Trouble."""

from __future__ import annotations

import math
from typing import Any, Callable

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .config import load_config
from .maze import Maze, Mulberry32, generate_maze
from .physics import PhysicsWorld, Tank, ray_nearest_wall, wrap_angle

OBS_DIM = 104


def _to_ego(vx: float, vy: float, cos_a: float, sin_a: float) -> tuple[float, float]:
    """Rotate world vector (vx, vy) into tank's ego-centric frame (forward=+x, right=+y)."""
    return (vx * cos_a + vy * sin_a, -vx * sin_a + vy * cos_a)


def extract_observation(
    world: PhysicsWorld,
    tank_id: int,
    use_bounce_raycast: bool = True,
) -> np.ndarray:
    """Extract normalized 58-dimensional ego-centric observation vector in [-1, 1]."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    self_tank = world.tanks[tank_id]
    enemy_tank = world.tanks[1 - tank_id] if len(world.tanks) >= 2 else None

    cos_a = math.cos(self_tank.angle)
    sin_a = math.sin(self_tank.angle)
    world_diag = max(1e-6, math.hypot(world.maze.width, world.maze.height))

    # 1. [0:12] Wall Raycast (12 dims)
    wall_dists = world.cast_wall_rays_from_tank(tank_id)
    max_wall_dist = max(1e-6, world.wall_ray_max_dist)
    n_wall = min(12, len(wall_dists))
    for i in range(n_wall):
        obs[i] = float(min(1.0, max(0.0, float(wall_dists[i]) / max_wall_dist)))

    # 2. [12:24] Bounce Raycast (12 dims = 3 rays x 4 values)
    if use_bounce_raycast:
        angles_deg = world.config["sensors"]["bounce_ray_angles_deg"]
        max_b_dist = max(1e-6, world.bounce_ray_max_dist)
        max_b_cnt = max(1.0, float(world.bounce_ray_max_bounces))
        for i, deg in enumerate(angles_deg[:3]):
            hit_e, hit_s, total_dist, num_bounces = world.cast_bounce_ray_from_tank(
                tank_id, math.radians(float(deg))
            )
            base = 12 + 4 * i
            obs[base + 0] = 1.0 if hit_e else 0.0
            obs[base + 1] = 1.0 if hit_s else 0.0
            obs[base + 2] = float(min(1.0, max(0.0, float(total_dist) / max_b_dist)))
            obs[base + 3] = float(min(1.0, max(0.0, float(num_bounces) / max_b_cnt)))

    # 3. [24:31] BFS/A* Navigation & Enemy Info (7 dims)
    if enemy_tank is not None and enemy_tank.alive:
        bfs_dx, bfs_dy, bfs_cell_dist = world.maze.get_bfs_direction(
            self_tank.x, self_tank.y, enemy_tank.x, enemy_tank.y
        )
        bfs_ego_x, bfs_ego_y = _to_ego(bfs_dx, bfs_dy, cos_a, sin_a)
        obs[24] = float(max(-1.0, min(1.0, bfs_ego_x)))
        obs[25] = float(max(-1.0, min(1.0, bfs_ego_y)))
        if bfs_cell_dist < 0:
            obs[26] = 1.0
        else:
            obs[26] = float(min(1.0, max(0.0, float(bfs_cell_dist) / max(1.0, float(world.maze.num_cells)))))

        dx_e = enemy_tank.x - self_tank.x
        dy_e = enemy_tank.y - self_tank.y
        ego_ex, ego_ey = _to_ego(dx_e, dy_e, cos_a, sin_a)
        obs[27] = float(max(-1.0, min(1.0, ego_ex / world_diag)))
        obs[28] = float(max(-1.0, min(1.0, ego_ey / world_diag)))
        obs[29] = float(max(-1.0, min(1.0, wrap_angle(enemy_tank.angle - self_tank.angle) / math.pi)))

        direct_dist = math.hypot(dx_e, dy_e)
        if direct_dist <= 1e-6:
            obs[30] = 1.0
        else:
            hit_w, wall_t, _, _, _ = ray_nearest_wall(
                self_tank.x,
                self_tank.y,
                dx_e / direct_dist,
                dy_e / direct_dist,
                direct_dist,
                world.maze.segments,
                -1,
                world.eps,
            )
            obs[30] = 0.0 if (hit_w and wall_t < direct_dist - 1e-4) else 1.0

    # 4. [31:55] Top 4 Dangerous Bullets (24 dims = 4 x 6)
    top_k = int(world.config["sensors"]["top_bullets_count"])
    b_speed = max(1e-6, world.bullet_speed)
    ranked_bullets: list[tuple[float, float, float, float, float, float, float, float, Any]] = []

    for bullet in world.bullets:
        rx = bullet.x - self_tank.x
        ry = bullet.y - self_tank.y
        dist = math.hypot(rx, ry)
        v_sq = bullet.vx * bullet.vx + bullet.vy * bullet.vy
        dot = rx * bullet.vx + ry * bullet.vy
        approaching = 1.0 if (-dot > 0.0) else 0.0
        t_cpa = min(1.5, max(0.0, -dot / max(v_sq, 1e-9)))
        cpa_dist = math.hypot(rx + bullet.vx * t_cpa, ry + bullet.vy * t_cpa)
        danger_score = cpa_dist + (0.0 if approaching > 0.0 else 0.5 * world_diag) + 0.15 * dist
        ranked_bullets.append((danger_score, dist, rx, ry, bullet.vx, bullet.vy, cpa_dist, approaching, bullet))

    ranked_bullets.sort(key=lambda item: (item[0], item[1]))
    for k in range(top_k):
        base = 31 + 6 * k
        if k < len(ranked_bullets):
            _, _, rx, ry, bvx, bvy, cpa_dist, approaching, _ = ranked_bullets[k]
            ego_rx, ego_ry = _to_ego(rx, ry, cos_a, sin_a)
            ego_vx, ego_vy = _to_ego(bvx, bvy, cos_a, sin_a)
            obs[base + 0] = float(max(-1.0, min(1.0, ego_rx / world_diag)))
            obs[base + 1] = float(max(-1.0, min(1.0, ego_ry / world_diag)))
            obs[base + 2] = float(max(-1.0, min(1.0, ego_vx / b_speed)))
            obs[base + 3] = float(max(-1.0, min(1.0, ego_vy / b_speed)))
            obs[base + 4] = float(min(1.0, max(0.0, cpa_dist / world_diag)))
            obs[base + 5] = float(approaching)
        else:
            obs[base + 4] = 1.0

    # 5. [55:58] Self Status (3 dims)
    obs[55] = float(
        min(1.0, max(0.0, float(world.max_bullets - self_tank.active_bullets) / max(1.0, float(world.max_bullets))))
    )
    obs[56] = float(
        min(1.0, max(0.0, self_tank.fire_cooldown_timer / max(1e-9, world.fire_cooldown)))
    )
    can_fire = self_tank.alive and self_tank.active_bullets < world.max_bullets and self_tank.fire_cooldown_timer <= 1e-9
    obs[57] = 1.0 if can_fire else 0.0

    # 6. [58:62] Wide Bounce Aim Scanner (+/-90 deg + direct angle, 4 dims)
    if use_bounce_raycast:
        found, best_rel, best_dist, best_bounces = world.scan_best_bounce_shot_from_tank(tank_id, 520.0)
        if found == 1:
            obs[58] = 1.0
            obs[59] = float(max(-1.0, min(1.0, best_rel / math.pi)))
            obs[60] = float(min(1.0, max(0.0, float(best_dist) / max(1e-6, world.bounce_ray_max_dist))))
            obs[61] = float(min(1.0, max(0.0, float(best_bounces) / max(1.0, float(world.bounce_ray_max_bounces)))))
        else:
            obs[58] = 0.0
            obs[59] = 0.0
            obs[60] = 1.0
            obs[61] = 1.0

    # 7. [62:66] Top-4 Bullet Direct Line-of-Sight Flags (4 dims)
    for k in range(min(4, len(ranked_bullets))):
        _, dist, rx, ry, _, _, _, _, _ = ranked_bullets[k]
        if dist <= 1e-6:
            obs[62 + k] = 1.0
        else:
            hit_w, wall_t, _, _, _ = ray_nearest_wall(
                self_tank.x + rx,
                self_tank.y + ry,
                -rx / dist,
                -ry / dist,
                dist,
                world.maze.segments,
                -1,
                world.eps,
            )
            obs[62 + k] = 0.0 if (hit_w and wall_t < dist - 2.0) else 1.0

    # 8. [66:69] 1-2 Bounce Predictive Dodge Vector (urgency, ego_x, ego_y)
    dodge_urgency, dodge_wx, dodge_wy = world.compute_predictive_dodge_from_tank(tank_id)
    dodge_ex, dodge_ey = _to_ego(dodge_wx, dodge_wy, cos_a, sin_a)
    obs[66] = float(min(1.0, max(0.0, dodge_urgency)))
    obs[67] = float(max(-1.0, min(1.0, dodge_ex)))
    obs[68] = float(max(-1.0, min(1.0, dodge_ey)))

    # 9. [69:71] Enemy Ego-Centric Velocity (2 dims)
    fwd_spd = max(1e-6, world.forward_speed)
    if enemy_tank is not None and enemy_tank.alive:
        evx, evy = _to_ego(enemy_tank.vx, enemy_tank.vy, cos_a, sin_a)
        obs[69] = float(max(-1.0, min(1.0, evx / fwd_spd)))
        obs[70] = float(max(-1.0, min(1.0, evy / fwd_spd)))

    # 10. [71:74] Laika Safe Lead+Ricochet Aim Scanner (3 dims)
    if use_bounce_raycast:
        raw_evx = enemy_tank.vx if (enemy_tank is not None and enemy_tank.alive) else 0.0
        raw_evy = enemy_tank.vy if (enemy_tank is not None and enemy_tank.alive) else 0.0
        l_found, l_rel, l_dist, _ = world.scan_laika_aim_from_tank(tank_id, raw_evx, raw_evy, 620.0)
        if l_found == 1:
            obs[71] = 1.0
            obs[72] = float(max(-1.0, min(1.0, l_rel / math.pi)))
            obs[73] = float(min(1.0, max(0.0, float(l_dist) / max(1e-6, world.bounce_ray_max_dist))))
        else:
            obs[71] = 0.0
            obs[72] = 0.0
            obs[73] = 1.0

    # 11. [74:76] Self Previous Action (2 dims)
    obs[74] = float(max(-1.0, min(1.0, float(self_tank.last_move - 1))))
    obs[75] = float(max(-1.0, min(1.0, float(self_tank.last_turn - 1))))

    # 12. [76:88] Extra Dangerous Bullets #5 & #6 (2 x 6 = 12 dims)
    for idx_extra, k in enumerate((4, 5)):
        base = 76 + 6 * idx_extra
        if k < len(ranked_bullets):
            _, _, rx, ry, bvx, bvy, cpa_dist, approaching, _ = ranked_bullets[k]
            ego_rx, ego_ry = _to_ego(rx, ry, cos_a, sin_a)
            ego_vx, ego_vy = _to_ego(bvx, bvy, cos_a, sin_a)
            obs[base + 0] = float(max(-1.0, min(1.0, ego_rx / world_diag)))
            obs[base + 1] = float(max(-1.0, min(1.0, ego_ry / world_diag)))
            obs[base + 2] = float(max(-1.0, min(1.0, ego_vx / b_speed)))
            obs[base + 3] = float(max(-1.0, min(1.0, ego_vy / b_speed)))
            obs[base + 4] = float(min(1.0, max(0.0, cpa_dist / world_diag)))
            obs[base + 5] = float(approaching)
        else:
            obs[base + 4] = 1.0

    # 13. [88:96] Top-4 Bullets 0-2 Bounce Threat Radar (4 x 2 = 8 dims)
    for k in range(4):
        base = 88 + 2 * k
        if k < len(ranked_bullets):
            bullet_obj = ranked_bullets[k][8]
            threat, t_norm = world.compute_bullet_bounce_threat_from_tank(bullet_obj, tank_id, 2.0)
            obs[base + 0] = float(min(1.0, max(0.0, threat)))
            obs[base + 1] = float(min(1.0, max(0.0, t_norm)))
        else:
            obs[base + 0] = 0.0
            obs[base + 1] = 1.0

    # 14. [96:104] Tactical Combat & Safety Awareness (8 dims)
    if enemy_tank is not None and enemy_tank.alive:
        enemy_can_fire = (
            enemy_tank.active_bullets < world.max_bullets
            and enemy_tank.fire_cooldown_timer <= 1e-9
        )
        obs[96] = 1.0 if enemy_can_fire else 0.0
        obs[97] = float(min(1.0, max(0.0, enemy_tank.fire_cooldown_timer / max(1e-9, world.fire_cooldown))))
        obs[98] = float(min(1.0, max(0.0, float(enemy_tank.active_bullets) / max(1.0, float(world.max_bullets)))))
        if use_bounce_raycast:
            e_hit_e, e_hit_s, e_dist, e_bounces = world.cast_bounce_ray_from_tank(1 - tank_id, 0.0)
            obs[99] = 1.0 if (e_hit_e == 1 and e_hit_s == 0 and e_bounces <= 2 and e_dist < 620.0) else 0.0
        else:
            obs[99] = 0.0
        to_self_ang = math.atan2(self_tank.y - enemy_tank.y, self_tank.x - enemy_tank.x)
        obs[100] = float(max(-1.0, min(1.0, math.cos(wrap_angle(enemy_tank.angle - to_self_ang)))))
    else:
        obs[96] = 0.0
        obs[97] = 1.0
        obs[98] = 0.0
        obs[99] = 0.0
        obs[100] = 0.0

    if use_bounce_raycast:
        safe_cone = world.is_shot_safe_cone(tank_id)
        obs[101] = 1.0 if safe_cone else 0.0
    else:
        obs[101] = 0.0

    self_fwd_ego, _ = _to_ego(self_tank.vx, self_tank.vy, cos_a, sin_a)
    obs[102] = float(max(-1.0, min(1.0, self_fwd_ego / fwd_spd)))
    if use_bounce_raycast:
        obs[103] = 1.0 if (can_fire and obs[101] > 0.5 and obs[12] > 0.5 and obs[13] < 0.5) else 0.0
    else:
        obs[103] = 0.0

    return np.clip(obs, -1.0, 1.0)


def _continuous_bfs_distance(maze: Maze, x: float, y: float, ex: float, ey: float) -> float:
    """Compute smooth BFS path distance in pixels from (x, y) to (ex, ey)."""
    sr, sc = maze.world_to_cell(x, y)
    tr, tc = maze.world_to_cell(ex, ey)
    src_idx = maze.cell_index(sr, sc)
    dst_idx = maze.cell_index(tr, tc)
    if src_idx == dst_idx:
        return math.hypot(ex - x, ey - y)

    cell_dist = int(maze.dist_table[src_idx, dst_idx])
    if cell_dist < 0:
        return math.hypot(ex - x, ey - y)

    next_idx = int(maze.next_cell_table[src_idx, dst_idx])
    nr, nc = maze.index_to_rc(next_idx)
    nx, ny = maze.cell_center(nr, nc)
    return math.hypot(nx - x, ny - y) + float(max(0, cell_dist - 1)) * maze.cell_size


class TankTroubleEnv(gym.Env):
    """Gymnasium 1v1 Tank Trouble environment with ego-centric observations and Curriculum hooks."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        opponent: Any = None,
        use_bounce_raycast: bool = True,
        wall_removal_ratio: float | None = None,
        shaping_weight: float = 1.0,
        self_kill_penalty: float | None = None,
        max_episode_steps: int | None = None,
        min_spawn_bfs_dist: int = 2,
        agent_id: int = 0,
        seed: int = 0,
        smoothness_penalty: float = 0.002,
        unsafe_shot_penalty: float = 0.30,
        ricochet_kill_bonus: float = 2.0,
        dodge_bonus: float = 0.03,
        dodge_danger_penalty: float = 0.0,
        dodge_drill: bool = False,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else load_config()

        self.action_space = spaces.MultiDiscrete([3, 3, 2])
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )

        self.agent_id = int(agent_id)
        self.enemy_id = 1 - self.agent_id
        self.opponent = opponent
        self.use_bounce_raycast = bool(use_bounce_raycast)

        maze_cfg = self.config["maze"]
        sim_cfg = self.config["simulation"]
        reward_cfg = self.config["rewards"]

        self.cols = int(maze_cfg["cols"])
        self.rows = int(maze_cfg["rows"])
        self.cell_size = float(maze_cfg["cell_size"])
        self.wall_removal_ratio = (
            float(wall_removal_ratio)
            if wall_removal_ratio is not None
            else float(maze_cfg["wall_removal_ratio"])
        )
        self.shaping_weight = float(shaping_weight)
        self.max_episode_steps = (
            int(max_episode_steps)
            if max_episode_steps is not None
            else int(sim_cfg["max_episode_steps"])
        )
        self.min_spawn_bfs_dist = int(min_spawn_bfs_dist)

        self.reward_kill_enemy = float(reward_cfg["kill_enemy"])
        self.reward_killed_by_enemy = float(reward_cfg["killed_by_enemy"])
        self.reward_self_kill = (
            float(self_kill_penalty)
            if self_kill_penalty is not None
            else float(reward_cfg["self_kill"])
        )
        self.reward_draw_timeout = float(reward_cfg["draw_timeout"])
        self.reward_shot_penalty = float(reward_cfg["shot_penalty"])
        self.reward_shaping_scale = float(reward_cfg["shaping_scale"])
        self.smoothness_penalty = float(smoothness_penalty)
        self.unsafe_shot_penalty = float(unsafe_shot_penalty)
        self.ricochet_kill_bonus = float(ricochet_kill_bonus)
        self.dodge_bonus = float(dodge_bonus)
        self.dodge_danger_penalty = float(dodge_danger_penalty)
        self.dodge_drill = bool(dodge_drill)

        self._seed_rng = Mulberry32(seed)
        self.world: PhysicsWorld | None = None
        self.current_seed: int = int(seed)
        self._prev_bfs_dist: float = 0.0
        self._step_idx: int = 0
        self._prev_agent_action: tuple[int, int, int] | None = None
        self._prev_dodge_urgency: float = 0.0

    def set_opponent(self, opponent: Any) -> None:
        """Swap opponent policy dynamically (for Curriculum or Self-Play)."""
        self.opponent = opponent

    def set_curriculum(
        self,
        wall_removal_ratio: float | None = None,
        shaping_weight: float | None = None,
        self_kill_penalty: float | None = None,
        smoothness_penalty: float | None = None,
        unsafe_shot_penalty: float | None = None,
        dodge_bonus: float | None = None,
        dodge_danger_penalty: float | None = None,
        dodge_drill: bool | None = None,
    ) -> None:
        """Adjust curriculum parameters between episodes."""
        if wall_removal_ratio is not None:
            self.wall_removal_ratio = float(wall_removal_ratio)
        if shaping_weight is not None:
            self.shaping_weight = float(shaping_weight)
        if self_kill_penalty is not None:
            self.reward_self_kill = float(self_kill_penalty)
        if smoothness_penalty is not None:
            self.smoothness_penalty = float(smoothness_penalty)
        if unsafe_shot_penalty is not None:
            self.unsafe_shot_penalty = float(unsafe_shot_penalty)
        if dodge_bonus is not None:
            self.dodge_bonus = float(dodge_bonus)
        if dodge_danger_penalty is not None:
            self.dodge_danger_penalty = float(dodge_danger_penalty)
        if dodge_drill is not None:
            self.dodge_drill = bool(dodge_drill)

    def _select_spawn_cells(self, maze: Maze, rng: Mulberry32) -> tuple[tuple[int, int], tuple[int, int]]:
        n_cells = maze.num_cells
        if n_cells <= 1:
            return (0, 0), (0, 0)

        idx0 = rng.next_int(n_cells)
        candidates = [
            idx
            for idx in range(n_cells)
            if idx != idx0 and int(maze.dist_table[idx0, idx]) >= self.min_spawn_bfs_dist
        ]
        if candidates:
            idx1 = candidates[rng.next_int(len(candidates))]
        else:
            idx1 = int(np.argmax(maze.dist_table[idx0]))
        return maze.index_to_rc(idx0), maze.index_to_rc(idx1)

    def _get_opponent_action(self) -> list[int]:
        assert self.world is not None
        enemy = self.world.tanks[self.enemy_id]
        if not enemy.alive or self.opponent is None:
            return [1, 1, 0]

        if hasattr(self.opponent, "act"):
            act = self.opponent.act(self.world, self.enemy_id)
        elif callable(self.opponent):
            enemy_obs = extract_observation(
                self.world, self.enemy_id, use_bounce_raycast=self.use_bounce_raycast
            )
            act = self.opponent(enemy_obs)
        else:
            return [1, 1, 0]

        return [int(act[0]), int(act[1]), int(act[2])]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if seed is not None:
            episode_seed = int(seed) & 0xFFFFFFFF
        else:
            episode_seed = self._seed_rng.next_uint32()

        self.current_seed = episode_seed
        rng = Mulberry32(episode_seed)

        maze = generate_maze(
            cols=self.cols,
            rows=self.rows,
            cell_size=self.cell_size,
            seed=episode_seed,
            wall_removal_ratio=self.wall_removal_ratio,
        )
        world = PhysicsWorld(maze, self.config)

        rc0, rc1 = self._select_spawn_cells(maze, rng)
        x0, y0 = maze.cell_center(rc0[0], rc0[1])
        x1, y1 = maze.cell_center(rc1[0], rc1[1])
        ang0 = rng.next_float() * 2.0 * math.pi - math.pi
        ang1 = rng.next_float() * 2.0 * math.pi - math.pi

        tanks = [Tank(0, 0.0, 0.0, 0.0), Tank(1, 0.0, 0.0, 0.0)]
        tanks[self.agent_id] = Tank(tank_id=self.agent_id, x=x0, y=y0, angle=ang0)
        tanks[self.enemy_id] = Tank(tank_id=self.enemy_id, x=x1, y=y1, angle=ang1)
        world.set_tanks(tanks)

        if self.opponent is not None and hasattr(self.opponent, "reset"):
            self.opponent.reset(seed=(episode_seed + 1) & 0xFFFFFFFF)

        self.world = world
        self._step_idx = 0
        self._prev_bfs_dist = _continuous_bfs_distance(maze, x0, y0, x1, y1)
        self._prev_agent_action = None
        self._prev_dodge_urgency = 0.0

        obs = extract_observation(
            self.world, self.agent_id, use_bounce_raycast=self.use_bounce_raycast
        )
        info = {
            "seed": episode_seed,
            "outcome": "ongoing",
            "steps": 0,
            "agent_self_killed": False,
            "enemy_self_killed": False,
        }
        return obs, info

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.world is None:
            raise RuntimeError("Environment must be reset() before calling step().")

        agent_act = [int(action[0]), int(action[1]), int(action[2])]
        opp_act = self._get_opponent_action()

        actions = [[1, 1, 0], [1, 1, 0]]
        actions[self.agent_id] = agent_act
        actions[self.enemy_id] = opp_act

        step_res = self.world.step(actions)
        self._step_idx += 1

        agent_tank = self.world.tanks[self.agent_id]
        enemy_tank = self.world.tanks[self.enemy_id]
        if self.dodge_drill and enemy_tank.alive and self.enemy_id in step_res["fired_by"]:
            enemy_tank.fire_cooldown_timer = min(
                enemy_tank.fire_cooldown_timer, self.world.fire_cooldown * 0.45
            )

        agent_self_killed = any(
            killer == self.agent_id and victim == self.agent_id
            for killer, victim in step_res["hits"]
        )
        enemy_self_killed = any(
            killer == self.enemy_id and victim == self.enemy_id
            for killer, victim in step_res["hits"]
        )
        agent_killed_enemy = any(
            killer == self.agent_id and victim == self.enemy_id
            for killer, victim in step_res["hits"]
        )
        enemy_killed_agent = any(
            killer == self.enemy_id and victim == self.agent_id
            for killer, victim in step_res["hits"]
        )

        reward = 0.0
        if self.agent_id in step_res["fired_by"]:
            reward += self.reward_shot_penalty
            if self.use_bounce_raycast and self.unsafe_shot_penalty > 0.0:
                if not self.world.is_shot_safe_cone(self.agent_id):
                    reward -= self.unsafe_shot_penalty

        terminated = False
        truncated = False
        outcome = "ongoing"

        agent_dead = not agent_tank.alive
        enemy_dead = not enemy_tank.alive

        if agent_dead or enemy_dead:
            terminated = True
            if agent_self_killed:
                reward += self.reward_self_kill
                outcome = "self_kill"
            elif enemy_killed_agent and not agent_killed_enemy and not enemy_dead:
                reward += self.reward_killed_by_enemy
                outcome = "loss"
            elif agent_killed_enemy and not agent_dead:
                reward += self.reward_kill_enemy
                if self.ricochet_kill_bonus > 0.0 and any(
                    killer == self.agent_id and victim == self.enemy_id and b_cnt >= 1
                    for (killer, victim), b_cnt in zip(
                        step_res["hits"], step_res.get("hit_bounces", [])
                    )
                ):
                    reward += self.ricochet_kill_bonus
                outcome = "win"
            elif enemy_self_killed and not agent_dead:
                reward += self.reward_kill_enemy
                outcome = "win"
            elif agent_dead and enemy_dead:
                # Simultaneous mutual hit
                if agent_killed_enemy:
                    reward += self.reward_kill_enemy + self.reward_killed_by_enemy
                outcome = "draw"
        elif self._step_idx >= self.max_episode_steps:
            truncated = True
            reward += self.reward_draw_timeout
            outcome = "draw"

        # Reward shaping & smoothness penalty (only on non-terminal steps)
        if not terminated and not truncated:
            in_dodge_danger = self._prev_dodge_urgency > 0.55
            if (
                not in_dodge_danger
                and self.smoothness_penalty > 0.0
                and self._prev_agent_action is not None
            ):
                pm, pt, _ = self._prev_agent_action
                cm, ct, _ = agent_act[0], agent_act[1], agent_act[2]
                if ct != pt:
                    if (ct == 0 and pt == 2) or (ct == 2 and pt == 0):
                        reward -= 2.0 * self.smoothness_penalty
                    else:
                        reward -= 0.5 * self.smoothness_penalty
                if cm != pm:
                    if (cm == 0 and pm == 2) or (cm == 2 and pm == 0):
                        reward -= 1.5 * self.smoothness_penalty
                    else:
                        reward -= 0.3 * self.smoothness_penalty

            if self.shaping_weight > 0.0:
                curr_bfs_dist = _continuous_bfs_distance(
                    self.world.maze, agent_tank.x, agent_tank.y, enemy_tank.x, enemy_tank.y
                )
                step_scale = max(1e-6, self.world.forward_speed * self.world.dt)
                delta = max(-1.5 * step_scale, min(1.5 * step_scale, self._prev_bfs_dist - curr_bfs_dist))
                if delta > 0.0 and curr_bfs_dist <= 200.0:
                    delta = 0.0
                reward += self.shaping_weight * self.reward_shaping_scale * (delta / step_scale)
                self._prev_bfs_dist = curr_bfs_dist

                if self.use_bounce_raycast:
                    hit_e, hit_s, _, _ = self.world.cast_bounce_ray_from_tank(self.agent_id, 0.0)
                    if hit_e == 1 and hit_s == 0:
                        reward += 0.5 * self.shaping_weight * self.reward_shaping_scale

        self._prev_agent_action = (agent_act[0], agent_act[1], agent_act[2])

        obs = extract_observation(
            self.world, self.agent_id, use_bounce_raycast=self.use_bounce_raycast
        )
        if not terminated and not truncated:
            curr_urg = float(obs[66])
            if curr_urg > 0.45 and self.dodge_danger_penalty > 0.0:
                reward -= self.dodge_danger_penalty * curr_urg
            if self._prev_dodge_urgency > 0.45 and curr_urg < 0.15 and self.dodge_bonus > 0.0:
                reward += self.dodge_bonus
            if (
                self.shaping_weight > 0.0
                and enemy_tank.alive
                and obs[30] > 0.5
                and math.hypot(enemy_tank.x - agent_tank.x, enemy_tank.y - agent_tank.y) < 115.0
            ):
                reward -= 0.004 * self.shaping_weight
            self._prev_dodge_urgency = curr_urg
        info = {
            "seed": self.current_seed,
            "outcome": outcome,
            "steps": self._step_idx,
            "agent_self_killed": agent_self_killed,
            "enemy_self_killed": enemy_self_killed,
            "agent_alive": agent_tank.alive,
            "enemy_alive": enemy_tank.alive,
        }
        return obs, float(reward), terminated, truncated, info
