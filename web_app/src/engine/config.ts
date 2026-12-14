import rawConfig from '../../../shared/config.json';

export interface GameConfig {
  simulation: {
    fps: number;
    dt: number;
    max_episode_seconds: number;
    max_episode_steps: number;
  };
  maze: {
    cols: number;
    rows: number;
    cell_size: number;
    wall_thickness: number;
    wall_removal_ratio: number;
  };
  tank: {
    radius: number;
    width: number;
    length: number;
    barrel_length: number;
    forward_speed: number;
    backward_speed: number;
    turn_speed: number;
    fire_cooldown: number;
    max_bullets: number;
  };
  bullet: {
    radius: number;
    speed: number;
    lifetime: number;
    self_immunity_time: number;
    max_bounces_per_step: number;
  };
  sensors: {
    wall_ray_count: number;
    wall_ray_max_dist: number;
    bounce_ray_angles_deg: number[];
    bounce_ray_max_bounces: number;
    bounce_ray_max_dist: number;
    top_bullets_count: number;
  };
  rewards: {
    kill_enemy: number;
    killed_by_enemy: number;
    self_kill: number;
    draw_timeout: number;
    shot_penalty: number;
    shaping_scale: number;
  };
  physics: {
    eps: number;
    bounce_push_eps: number;
    collision_iterations: number;
  };
}

export const GAME_CONFIG: GameConfig = rawConfig as GameConfig;
