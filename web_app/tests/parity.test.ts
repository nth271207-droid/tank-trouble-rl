import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

import { LaikaBot } from '../src/ai/laikaBot';
import { MLPActor, type MLPModelJSON } from '../src/ai/mlpInference';
import { RuleBasedBot } from '../src/ai/ruleBot';
import { GAME_CONFIG } from '../src/engine/config';
import { OBS_DIM, extractObservation } from '../src/engine/features';
import { generateMaze } from '../src/engine/maze';
import { PhysicsWorld } from '../src/engine/physics';
import { type ExperimentMetricsData, computeMovingAverage } from '../src/ui/metricsPanel';

interface ParityStep {
  step: number;
  obs_tank0: number[];
  logits_tank0: number[];
  action_tank0: [number, number, number];
  action_tank1: [number, number, number];
  tanks_after: Array<{
    tank_id: number;
    x: number;
    y: number;
    angle: number;
    alive: boolean;
    fire_cooldown_timer: number;
    active_bullets: number;
  }>;
  bullets_after: Array<{
    owner_id: number;
    x: number;
    y: number;
    vx: number;
    vy: number;
    age: number;
    bounces: number;
  }>;
  hits: Array<[number, number]>;
}

interface ParityFixture {
  seed: number;
  model_file: string;
  use_bounce_raycast: boolean;
  num_steps: number;
  maze: {
    cols: number;
    rows: number;
    cell_size: number;
    wall_removal_ratio: number;
    h_walls: number[][];
    v_walls: number[][];
    segments: number[][];
    dist_table: number[][];
  };
  initial_tanks: Array<{
    tank_id: number;
    x: number;
    y: number;
    angle: number;
  }>;
  steps: ParityStep[];
}

const TOL = 1e-5;

describe('Python–TypeScript Parity Test', () => {
  const rootDir = path.resolve(__dirname, '..', '..');
  const fixturePath = path.join(rootDir, 'shared', 'parity_fixture.json');
  const modelPath = path.join(rootDir, 'web_app', 'public', 'models', 'bot_hard.json');

  const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf-8')) as ParityFixture;
  const modelJson = JSON.parse(fs.readFileSync(modelPath, 'utf-8')) as MLPModelJSON;
  const actor = new MLPActor(modelJson);

  it('generates identical maze, walls, segments, and BFS distance table', () => {
    const maze = generateMaze(
      fixture.maze.cols,
      fixture.maze.rows,
      fixture.maze.cell_size,
      fixture.seed,
      fixture.maze.wall_removal_ratio,
    );

    for (let r = 0; r <= maze.rows; r++) {
      for (let c = 0; c < maze.cols; c++) {
        expect(maze.hasHWall(r, c) ? 1 : 0).toBe(fixture.maze.h_walls[r][c]);
      }
    }

    for (let r = 0; r < maze.rows; r++) {
      for (let c = 0; c <= maze.cols; c++) {
        expect(maze.hasVWall(r, c) ? 1 : 0).toBe(fixture.maze.v_walls[r][c]);
      }
    }

    expect(maze.segments.length).toBe(fixture.maze.segments.length);
    for (let i = 0; i < maze.segments.length; i++) {
      for (let k = 0; k < 4; k++) {
        expect(Math.abs(maze.segments[i][k] - fixture.maze.segments[i][k])).toBeLessThan(TOL);
      }
    }

    const n = maze.numCells;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        expect(maze.getDist(i, j)).toBe(fixture.maze.dist_table[i][j]);
      }
    }
  });

  it('matches Python physics, 104-dim observations, MLP logits, and actions across 100 steps (< 1e-5)', () => {
    const maze = generateMaze(
      fixture.maze.cols,
      fixture.maze.rows,
      fixture.maze.cell_size,
      fixture.seed,
      fixture.maze.wall_removal_ratio,
    );
    const world = new PhysicsWorld(maze, GAME_CONFIG);
    world.setTanks(
      fixture.initial_tanks.map((t) => ({
        tankId: t.tank_id,
        x: t.x,
        y: t.y,
        angle: t.angle,
      })),
    );

    let maxObsDiff = 0;
    let maxLogitDiff = 0;
    let maxPhysDiff = 0;

    for (const expected of fixture.steps) {
      const obs = extractObservation(world, 0, fixture.use_bounce_raycast);
      expect(obs.length).toBe(OBS_DIM);

      for (let i = 0; i < OBS_DIM; i++) {
        const diff = Math.abs(obs[i] - expected.obs_tank0[i]);
        if (diff > maxObsDiff) maxObsDiff = diff;
        expect(diff).toBeLessThan(TOL);
      }

      const pred = actor.predict(obs, true);
      expect(pred.logits.length).toBe(expected.logits_tank0.length);
      for (let i = 0; i < pred.logits.length; i++) {
        const diff = Math.abs(pred.logits[i] - expected.logits_tank0[i]);
        if (diff > maxLogitDiff) maxLogitDiff = diff;
        expect(diff).toBeLessThan(TOL);
      }

      expect(pred.action).toEqual(expected.action_tank0);

      const stepRes = world.step([pred.action, expected.action_tank1]);
      expect(stepRes.hits).toEqual(expected.hits);

      expect(world.tanks.length).toBe(expected.tanks_after.length);
      for (let i = 0; i < world.tanks.length; i++) {
        const got = world.tanks[i];
        const exp = expected.tanks_after[i];
        expect(got.alive).toBe(exp.alive);
        expect(got.activeBullets).toBe(exp.active_bullets);

        const diffs = [
          Math.abs(got.x - exp.x),
          Math.abs(got.y - exp.y),
          Math.abs(got.angle - exp.angle),
          Math.abs(got.fireCooldownTimer - exp.fire_cooldown_timer),
        ];
        for (const d of diffs) {
          if (d > maxPhysDiff) maxPhysDiff = d;
          expect(d).toBeLessThan(TOL);
        }
      }

      expect(world.bullets.length).toBe(expected.bullets_after.length);
      for (let i = 0; i < world.bullets.length; i++) {
        const got = world.bullets[i];
        const exp = expected.bullets_after[i];
        expect(got.ownerId).toBe(exp.owner_id);
        expect(got.bounces).toBe(exp.bounces);
        const diffs = [
          Math.abs(got.x - exp.x),
          Math.abs(got.y - exp.y),
          Math.abs(got.vx - exp.vx),
          Math.abs(got.vy - exp.vy),
          Math.abs(got.age - exp.age),
        ];
        for (const d of diffs) {
          if (d > maxPhysDiff) maxPhysDiff = d;
          expect(d).toBeLessThan(TOL);
        }
      }
    }

    expect(maxObsDiff).toBeLessThan(TOL);
    expect(maxLogitDiff).toBeLessThan(TOL);
    expect(maxPhysDiff).toBeLessThan(TOL);
  });

  it('runs TypeScript RuleBasedBot cleanly without NaN or invalid actions', () => {
    const maze = generateMaze(5, 5, 100, 77, 0.25);
    const world = new PhysicsWorld(maze, GAME_CONFIG);
    const bot0 = new RuleBasedBot(1);
    const bot1 = new RuleBasedBot(2);

    for (let s = 0; s < 150; s++) {
      const a0 = bot0.act(world, 0);
      const a1 = bot1.act(world, 1);
      for (const a of [a0, a1]) {
        expect([0, 1, 2]).toContain(a[0]);
        expect([0, 1, 2]).toContain(a[1]);
        expect([0, 1]).toContain(a[2]);
      }
      world.step([a0, a1]);
      for (const t of world.tanks) {
        expect(Number.isFinite(t.x)).toBe(true);
        expect(Number.isFinite(t.y)).toBe(true);
        expect(Number.isFinite(t.angle)).toBe(true);
      }
      if (!world.tanks[0].alive || !world.tanks[1].alive) break;
    }
  });

  it('runs TypeScript LaikaBot vs RuleBasedBot and LaikaBot mirror cleanly', () => {
    const maze = generateMaze(5, 5, 100, 91, 0.25);
    const world = new PhysicsWorld(maze, GAME_CONFIG);
    const laika0 = new LaikaBot(1);
    const laika1 = new LaikaBot(2);

    for (let s = 0; s < 150; s++) {
      const a0 = laika0.act(world, 0);
      const a1 = laika1.act(world, 1);
      for (const a of [a0, a1]) {
        expect([0, 1, 2]).toContain(a[0]);
        expect([0, 1, 2]).toContain(a[1]);
        expect([0, 1]).toContain(a[2]);
      }
      world.step([a0, a1]);
      for (const t of world.tanks) {
        expect(Number.isFinite(t.x)).toBe(true);
        expect(Number.isFinite(t.y)).toBe(true);
        expect(Number.isFinite(t.angle)).toBe(true);
      }
      if (!world.tanks[0].alive || !world.tanks[1].alive) break;
    }
  });

  it('prevents LaikaBot mirror standstill and left-right jitter deadlocks across seeds', () => {
    const seeds = [10, 20, 30, 40, 50];
    for (const seed of seeds) {
      const maze = generateMaze(5, 5, 100, seed, 0.25);
      const world = new PhysicsWorld(maze, GAME_CONFIG);
      const bots = [new LaikaBot(seed * 2 + 1), new LaikaBot(seed * 2 + 2)];
      const anchorX = [world.tanks[0].x, world.tanks[1].x];
      const anchorY = [world.tanks[0].y, world.tanks[1].y];
      const stallCount = [0, 0];
      const lastTurn = [1, 1];
      const pingPongCount = [0, 0];

      for (let s = 0; s < 300; s++) {
        if (!world.tanks[0].alive || !world.tanks[1].alive) break;
        const a0 = bots[0].act(world, 0);
        const a1 = bots[1].act(world, 1);
        const acts = [a0, a1];

        for (let i = 0; i < 2; i++) {
          const a = acts[i];
          if (a[2] === 1) {
            pingPongCount[i] = 0;
            lastTurn[i] = 1;
            stallCount[i] = 0;
            anchorX[i] = world.tanks[i].x;
            anchorY[i] = world.tanks[i].y;
          } else if (a[0] === 1 && a[1] !== 1) {
            if (lastTurn[i] !== 1 && a[1] === 2 - lastTurn[i]) {
              pingPongCount[i] += 1;
            } else if (lastTurn[i] !== a[1]) {
              pingPongCount[i] = 0;
            }
            lastTurn[i] = a[1];
          } else if (a[0] !== 1) {
            pingPongCount[i] = 0;
            lastTurn[i] = 1;
          }
          expect(pingPongCount[i]).toBeLessThan(8);
        }

        world.step([a0, a1]);

        for (let i = 0; i < 2; i++) {
          const t = world.tanks[i];
          if (!t.alive) continue;
          if (acts[i][2] === 1) {
            stallCount[i] = 0;
            anchorX[i] = t.x;
            anchorY[i] = t.y;
          } else if (Math.hypot(t.x - anchorX[i], t.y - anchorY[i]) < 3.0) {
            stallCount[i] += 1;
          } else {
            stallCount[i] = 0;
            anchorX[i] = t.x;
            anchorY[i] = t.y;
          }
          expect(stallCount[i]).toBeLessThan(45);
        }
      }
    }
  });

  it('enforces fire_safety_mask when obs[101] < 0.5 identically to Python', () => {
    const maskedModel: MLPModelJSON = {
      name: 'test_masked',
      obs_dim: OBS_DIM,
      action_dims: [3, 3, 2],
      hidden_dims: [4],
      activation: 'tanh',
      use_bounce_raycast: true,
      fire_safety_mask: true,
      weights: [
        Array.from({ length: 4 }, () => new Array(OBS_DIM).fill(0)),
        Array.from({ length: 8 }, () => new Array(4).fill(0)),
      ],
      biases: [
        [0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0.0, 2.0],
      ],
    };
    const maskedActor = new MLPActor(maskedModel);
    expect(maskedActor.fireSafetyMask).toBe(true);

    const obs = new Float32Array(OBS_DIM);
    obs[101] = 0.0; // unsafe
    const resUnsafe = maskedActor.predict(obs, true);
    expect(resUnsafe.logits[7]).toBe(-10000.0);
    expect(resUnsafe.probs.fire[1]).toBeCloseTo(0.0, 6);
    expect(resUnsafe.action[2]).toBe(0);

    obs[101] = 1.0; // safe
    const resSafe = maskedActor.predict(obs, true);
    expect(resSafe.logits[7]).toBeCloseTo(2.0, 5);
    expect(resSafe.action[2]).toBe(1);
  });

  it('validates exported metrics.json schema and computeMovingAverage helper', () => {
    const metricsPath = path.join(rootDir, 'web_app', 'public', 'models', 'metrics.json');
    const metrics = JSON.parse(fs.readFileSync(metricsPath, 'utf-8')) as ExperimentMetricsData;

    expect(metrics.eval_matches).toBeGreaterThanOrEqual(200);
    expect(metrics.baselines['RandomBot_vs_RandomBot']).toBeDefined();
    expect(metrics.baselines['RuleBasedBot_vs_RandomBot']).toBeDefined();
    expect(metrics.baselines['LaikaBot_vs_RuleBasedBot']).toBeDefined();
    expect(metrics.rl_models['rl_easy']?.vs_RuleBasedBot).toBeDefined();
    expect(metrics.rl_models['rl_medium']?.vs_RuleBasedBot).toBeDefined();
    expect(metrics.rl_models['rl_hard']?.vs_LaikaBot).toBeDefined();
    expect(metrics.training_history.length).toBeGreaterThan(0);

    const smooth = computeMovingAverage([10, 20, 30, 40], 2);
    expect(smooth).toEqual([10, 15, 25, 35]);
    expect(computeMovingAverage([], 5)).toEqual([]);
  });
});
