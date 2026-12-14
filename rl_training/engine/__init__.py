"""Core maze, 2D physics, and Gymnasium RL environment exports."""

from .config import DEFAULT_CONFIG_PATH, load_config
from .maze import Maze, Mulberry32, build_maze_from_walls, generate_maze
from .physics import (
    HAS_NUMBA,
    Bullet,
    PhysicsWorld,
    Tank,
    advance_bullet_step,
    cast_bounce_ray,
    cast_wall_rays,
    compute_predictive_dodge_vector,
    ray_nearest_wall,
    resolve_circle_walls,
    scan_best_bounce_shot,
    scan_laika_aim,
    segment_circle_hit,
    sweep_spawn_muzzle,
    wrap_angle,
)
from .tank_env import OBS_DIM, TankTroubleEnv, extract_observation

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "load_config",
    "Maze",
    "Mulberry32",
    "build_maze_from_walls",
    "generate_maze",
    "HAS_NUMBA",
    "Bullet",
    "PhysicsWorld",
    "Tank",
    "advance_bullet_step",
    "cast_bounce_ray",
    "cast_wall_rays",
    "compute_predictive_dodge_vector",
    "ray_nearest_wall",
    "resolve_circle_walls",
    "scan_best_bounce_shot",
    "scan_laika_aim",
    "segment_circle_hit",
    "sweep_spawn_muzzle",
    "wrap_angle",
    "OBS_DIM",
    "TankTroubleEnv",
    "extract_observation",
]
