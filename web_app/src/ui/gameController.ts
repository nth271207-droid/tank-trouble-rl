import { LaikaBot } from '../ai/laikaBot';
import { type ActionProbabilities, MLPActor, loadMLPModel } from '../ai/mlpInference';
import { RuleBasedBot } from '../ai/ruleBot';
import { SoundEngine } from '../audio/soundEffects';
import { GAME_CONFIG } from '../engine/config';
import { extractObservation, extractXRayTelemetry } from '../engine/features';
import { Mulberry32, generateMaze, selectSpawnCells } from '../engine/maze';
import { type BulletState, PhysicsWorld, type TankState, wrapAngle } from '../engine/physics';
import { KeyboardController } from './input';
import { ArenaRenderer } from './renderer';

export type GameMode = 'human_vs_ai' | 'bot_vs_bot';
export type BotKind = 'laika' | 'rule' | 'rl_easy' | 'rl_medium' | 'rl_hard';
export type OpponentKind = BotKind;

export const BOT_DISPLAY_NAME: Record<BotKind, string> = {
  laika: 'Laika Pro',
  rule: 'Rule AI',
  rl_easy: 'RL Easy',
  rl_medium: 'RL Medium',
  rl_hard: 'RL Hard',
};

export interface HudState {
  mode: GameMode;
  bot0: BotKind;
  bot1: BotKind;
  opponent: BotKind;
  xrayTankIndex: 0 | 1;
  paused: boolean;
  xrayEnabled: boolean;
  soundEnabled: boolean;
  score0: number;
  score1: number;
  ammo0: number;
  ammo1: number;
  maxBullets: number;
  seed: number;
  roundTimeSec: number;
  statusBanner: string;
  probs: ActionProbabilities | null;
  xrayTargetLabel: string;
}

export class GameController {
  private readonly renderer: ArenaRenderer;
  private readonly input: KeyboardController;
  private readonly onHudUpdate: (state: HudState) => void;

  private mode: GameMode = 'human_vs_ai';
  private bot0Kind: BotKind = 'rl_hard';
  private bot1Kind: BotKind = 'laika';
  private xrayTankIndex: 0 | 1 = 0;
  private paused = false;
  private xrayEnabled = true;

  private score0 = 0;
  private score1 = 0;
  private currentSeed = 42;
  private world!: PhysicsWorld;
  private readonly laikaBot0 = new LaikaBot(1);
  private readonly laikaBot1 = new LaikaBot(2);
  private readonly ruleBot0 = new RuleBasedBot(1);
  private readonly ruleBot1 = new RuleBasedBot(2);
  private readonly modelCache = new Map<string, MLPActor>();
  private readonly sound = new SoundEngine();
  private loadingModel = false;

  private lastProbs: ActionProbabilities | null = null;
  private statusBanner = 'Ready';
  private roundEndCooldown = 0;
  private rafId: number | null = null;
  private lastFrameTime = 0;
  private accumulator = 0;
  private prevTanks: Array<{ x: number; y: number; angle: number }> = [];
  private prevBullets = new WeakMap<BulletState, { x: number; y: number; bounces: number }>();
  private readonly lastAiAction = new Map<number, [number, number, number]>();
  private readonly aiMoveHold = new Map<number, number>();
  private readonly aiTurnHold = new Map<number, number>();

  constructor(
    canvas: HTMLCanvasElement,
    onHudUpdate: (state: HudState) => void,
  ) {
    this.renderer = new ArenaRenderer(canvas);
    this.onHudUpdate = onHudUpdate;
    this.input = new KeyboardController({
      onTogglePause: () => this.togglePause(),
      onNewMaze: () => this.newMaze(),
      onToggleXRay: () => this.toggleXRay(),
      onToggleSound: () => this.toggleSound(),
    });
    this.setupRound(this.currentSeed);
  }

  private static isRlBot(kind: BotKind): kind is 'rl_easy' | 'rl_medium' | 'rl_hard' {
    return kind === 'rl_easy' || kind === 'rl_medium' || kind === 'rl_hard';
  }

  private async ensureModelsLoaded(): Promise<void> {
    const modelUrls: Record<'rl_easy' | 'rl_medium' | 'rl_hard', string> = {
      rl_easy: './models/bot_easy.json',
      rl_medium: './models/bot_medium.json',
      rl_hard: './models/bot_hard.json',
    };

    const kindsToCheck: BotKind[] =
      this.mode === 'bot_vs_bot' ? [this.bot0Kind, this.bot1Kind] : [this.bot1Kind];

    const uniqueToLoad = Array.from(
      new Set(
        kindsToCheck
          .filter(GameController.isRlBot)
          .filter((k) => !this.modelCache.has(k)),
      ),
    );
    if (uniqueToLoad.length === 0) return;

    this.loadingModel = true;
    this.statusBanner = 'Loading AI model...';
    this.emitHud();
    try {
      await Promise.all(
        uniqueToLoad.map(async (kind) => {
          const actor = await loadMLPModel(modelUrls[kind]);
          this.modelCache.set(kind, actor);
        }),
      );
      this.statusBanner = this.defaultReadyBanner();
    } catch (err) {
      this.statusBanner = `Model load error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      this.loadingModel = false;
      this.emitHud();
    }
  }

  private player0Display(): string {
    if (this.mode === 'human_vs_ai') return 'Player';
    return this.bot0Kind === this.bot1Kind
      ? `${BOT_DISPLAY_NAME[this.bot0Kind]} (Green)`
      : BOT_DISPLAY_NAME[this.bot0Kind];
  }

  private player1Display(): string {
    if (this.mode === 'human_vs_ai') return BOT_DISPLAY_NAME[this.bot1Kind];
    return this.bot0Kind === this.bot1Kind
      ? `${BOT_DISPLAY_NAME[this.bot1Kind]} (Red)`
      : BOT_DISPLAY_NAME[this.bot1Kind];
  }

  private defaultReadyBanner(): string {
    if (this.mode === 'bot_vs_bot') {
      return `${this.player0Display()} vs. ${this.player1Display()}`;
    }
    return `Player vs. ${BOT_DISPLAY_NAME[this.bot1Kind]}`;
  }

  private setupRound(seed: number): void {
    this.currentSeed = seed >>> 0;
    const rng = new Mulberry32(this.currentSeed);
    const maze = generateMaze(
      GAME_CONFIG.maze.cols,
      GAME_CONFIG.maze.rows,
      GAME_CONFIG.maze.cell_size,
      this.currentSeed,
      GAME_CONFIG.maze.wall_removal_ratio,
    );
    this.world = new PhysicsWorld(maze, GAME_CONFIG);

    const [rc0, rc1] = selectSpawnCells(maze, rng, 2);
    const [x0, y0] = maze.cellCenter(rc0[0], rc0[1]);
    const [x1, y1] = maze.cellCenter(rc1[0], rc1[1]);
    const ang0 = rng.nextFloat() * 2 * Math.PI - Math.PI;
    const ang1 = rng.nextFloat() * 2 * Math.PI - Math.PI;

    this.world.setTanks([
      { tankId: 0, x: x0, y: y0, angle: ang0 },
      { tankId: 1, x: x1, y: y1, angle: ang1 },
    ]);
    this.laikaBot0.reset((this.currentSeed + 1) >>> 0);
    this.laikaBot1.reset((this.currentSeed + 2) >>> 0);
    this.ruleBot0.reset((this.currentSeed + 1) >>> 0);
    this.ruleBot1.reset((this.currentSeed + 2) >>> 0);
    this.renderer.clearParticles();
    this.roundEndCooldown = 0;
    this.accumulator = 0;
    this.lastProbs = null;
    this.lastAiAction.clear();
    this.aiMoveHold.clear();
    this.aiTurnHold.clear();
    this.prevTanks = this.world.tanks.map((t) => ({ x: t.x, y: t.y, angle: t.angle }));
    this.prevBullets = new WeakMap<BulletState, { x: number; y: number; bounces: number }>();
    if (!this.loadingModel) {
      this.statusBanner = this.defaultReadyBanner();
    }
    this.emitHud();
  }

  async start(): Promise<void> {
    await this.ensureModelsLoaded();
    this.lastFrameTime = performance.now();
    const loop = (now: number): void => {
      const frameDt = Math.min(0.1, (now - this.lastFrameTime) / 1000.0);
      this.lastFrameTime = now;
      this.update(frameDt);
      this.draw();
      this.rafId = requestAnimationFrame(loop);
    };
    this.rafId = requestAnimationFrame(loop);
  }

  destroy(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.input.destroy();
    this.sound.destroy();
  }

  async setMode(mode: GameMode): Promise<void> {
    this.sound.unlock();
    this.mode = mode;
    this.score0 = 0;
    this.score1 = 0;
    this.paused = false;
    await this.ensureModelsLoaded();
    this.setupRound(this.currentSeed);
  }

  async setBot0(kind: BotKind): Promise<void> {
    this.sound.unlock();
    this.bot0Kind = kind;
    this.score0 = 0;
    this.score1 = 0;
    this.paused = false;
    await this.ensureModelsLoaded();
    this.setupRound(this.currentSeed);
  }

  async setBot1(kind: BotKind): Promise<void> {
    this.sound.unlock();
    this.bot1Kind = kind;
    this.score0 = 0;
    this.score1 = 0;
    this.paused = false;
    await this.ensureModelsLoaded();
    this.setupRound(this.currentSeed);
  }

  async setOpponent(opponent: BotKind): Promise<void> {
    await this.setBot1(opponent);
  }

  setXRayTank(idx: 0 | 1): void {
    this.xrayTankIndex = idx;
    this.emitHud();
  }

  isPaused(): boolean {
    return this.paused;
  }

  setPaused(paused: boolean): void {
    if (this.paused === paused) return;
    this.paused = paused;
    this.statusBanner = this.paused ? 'Paused — Press P to resume' : this.defaultReadyBanner();
    this.emitHud();
  }

  togglePause(): void {
    this.sound.unlock();
    this.paused = !this.paused;
    this.statusBanner = this.paused ? 'Paused — Press P to resume' : this.defaultReadyBanner();
    this.emitHud();
  }

  toggleXRay(): void {
    this.xrayEnabled = !this.xrayEnabled;
    this.sound.playUiClick();
    this.emitHud();
  }

  toggleSound(): void {
    const enabled = this.sound.toggle();
    if (enabled) {
      this.sound.playUiClick();
    }
    this.emitHud();
  }

  newMaze(): void {
    const nextSeed = Math.floor(Math.random() * 0xffffffff);
    this.paused = false;
    this.sound.playUiClick();
    this.setupRound(nextSeed);
  }

  resetMatch(): void {
    this.score0 = 0;
    this.score1 = 0;
    this.paused = false;
    this.sound.playUiClick();
    this.setupRound(this.currentSeed);
  }

  private getAiAction(
    tankId: number,
    kind: BotKind,
  ): { action: [number, number, number]; probs: ActionProbabilities } {
    if (!this.world.tanks[tankId].alive) {
      return {
        action: [1, 1, 0],
        probs: { move: [0, 1, 0], turn: [0, 1, 0], fire: [1, 0] },
      };
    }

    const ruleBot = tankId === 0 ? this.ruleBot0 : this.ruleBot1;
    const laikaBot = tankId === 0 ? this.laikaBot0 : this.laikaBot1;

    if (kind === 'laika') {
      return laikaBot.actWithProbs(this.world, tankId);
    }
    if (kind === 'rule') {
      return ruleBot.actWithProbs(this.world, tankId);
    }

    const actor = this.modelCache.get(kind);
    if (!actor) {
      return ruleBot.actWithProbs(this.world, tankId);
    }

    const obs = extractObservation(this.world, tankId, actor.useBounceRaycast);
    const pred = actor.predict(obs, true);
    const prevAct = this.lastAiAction.get(tankId);
    const dodgeUrgency = obs[66] ?? 0;

    const smoothHead = (
      prevVal: number | undefined,
      predVal: number,
      headProbs: readonly number[],
    ): number => {
      if (prevVal === undefined || predVal === prevVal) return predVal;
      const isOpposite = (prevVal === 0 && predVal === 2) || (prevVal === 2 && predVal === 0);
      const margin = isOpposite ? 0.14 : 0.06;
      return headProbs[predVal] - headProbs[prevVal] > margin ? predVal : prevVal;
    };

    let moveAct = smoothHead(prevAct?.[0], pred.action[0], pred.probs.move);
    let turnAct = smoothHead(prevAct?.[1], pred.action[1], pred.probs.turn);

    let mHold = this.aiMoveHold.get(tankId) ?? 0;
    if (
      prevAct !== undefined &&
      mHold > 0 &&
      dodgeUrgency < 0.60 &&
      ((prevAct[0] === 0 && moveAct === 2) || (prevAct[0] === 2 && moveAct === 0))
    ) {
      moveAct = prevAct[0];
      mHold -= 1;
    } else if (moveAct !== 1 && prevAct?.[0] !== moveAct) {
      mHold = 3;
    } else if (mHold > 0) {
      mHold -= 1;
    }
    this.aiMoveHold.set(tankId, mHold);

    let tHold = this.aiTurnHold.get(tankId) ?? 0;
    if (
      prevAct !== undefined &&
      tHold > 0 &&
      dodgeUrgency < 0.60 &&
      ((prevAct[1] === 0 && turnAct === 2) || (prevAct[1] === 2 && turnAct === 0))
    ) {
      turnAct = prevAct[1];
      tHold -= 1;
    } else if (turnAct !== 1 && prevAct?.[1] !== turnAct) {
      tHold = 3;
    } else if (tHold > 0) {
      tHold -= 1;
    }
    this.aiTurnHold.set(tankId, tHold);

    const chosen: [number, number, number] = [moveAct, turnAct, pred.action[2]];
    this.lastAiAction.set(tankId, chosen);
    return { action: chosen, probs: pred.probs };
  }

  private stepSimulation(): void {
    if (this.roundEndCooldown > 0) {
      this.roundEndCooldown -= this.world.dt;
      if (this.roundEndCooldown <= 0) {
        const nextSeed = (this.currentSeed + 1) >>> 0;
        this.setupRound(nextSeed);
      }
      return;
    }

    let act0: [number, number, number];
    let act1: [number, number, number];

    if (this.mode === 'human_vs_ai') {
      act0 = this.input.getHumanAction();
      const aiRes = this.getAiAction(1, this.bot1Kind);
      act1 = aiRes.action;
      this.lastProbs = aiRes.probs;
    } else {
      const p0Res = this.getAiAction(0, this.bot0Kind);
      const p1Res = this.getAiAction(1, this.bot1Kind);
      act0 = p0Res.action;
      act1 = p1Res.action;
      this.lastProbs = this.xrayTankIndex === 0 ? p0Res.probs : p1Res.probs;
    }

    this.prevTanks = this.world.tanks.map((t) => ({ x: t.x, y: t.y, angle: t.angle }));
    this.prevBullets = new WeakMap<BulletState, { x: number; y: number; bounces: number }>();
    const prevBulletSet = new Set<BulletState>(this.world.bullets);
    for (const b of this.world.bullets) {
      this.prevBullets.set(b, { x: b.x, y: b.y, bounces: b.bounces });
    }

    const res = this.world.step([act0, act1]);

    for (const shooterId of res.firedBy) {
      this.sound.playFire(shooterId === 0);
    }

    let maxBounce = 0;
    let hadBounce = false;
    for (const b of this.world.bullets) {
      const prev = this.prevBullets.get(b);
      if (prev && b.bounces > prev.bounces) {
        hadBounce = true;
        if (b.bounces > maxBounce) maxBounce = b.bounces;
      }
    }
    for (const hb of res.hitBounces) {
      if (hb > 0) {
        hadBounce = true;
        if (hb > maxBounce) maxBounce = hb;
      }
    }
    if (hadBounce) {
      this.sound.playBounce(maxBounce);
    }

    if (res.killedIds.length === 0 && prevBulletSet.size > 0) {
      const liveSet = new Set(this.world.bullets);
      for (const b of prevBulletSet) {
        if (!liveSet.has(b)) {
          this.sound.playBulletExpire();
          break;
        }
      }
    }

    for (const killedId of res.killedIds) {
      const t = this.world.tanks[killedId];
      this.renderer.spawnExplosion(t.x, t.y, killedId === 0 ? '#1ce01c' : '#e61919');
    }
    if (res.killedIds.length > 0) {
      this.sound.playExplosion();
    }

    const alive0 = this.world.tanks[0].alive;
    const alive1 = this.world.tanks[1].alive;

    if (!alive0 || !alive1) {
      if (!alive0 && !alive1) {
        this.statusBanner = 'Draw — Mutual elimination';
        this.sound.playRoundOutcome('draw');
      } else if (alive0 && !alive1) {
        this.score0++;
        this.statusBanner =
          this.mode === 'human_vs_ai'
            ? 'You win! (+1)'
            : `${this.player0Display()} scores! (+1)`;
        this.sound.playRoundOutcome('win');
      } else {
        this.score1++;
        this.statusBanner =
          this.mode === 'human_vs_ai'
            ? `${BOT_DISPLAY_NAME[this.bot1Kind]} wins! (+1)`
            : `${this.player1Display()} scores! (+1)`;
        this.sound.playRoundOutcome(this.mode === 'human_vs_ai' ? 'loss' : 'win');
      }
      this.roundEndCooldown = 1.6;
    } else if (this.world.stepCount >= GAME_CONFIG.simulation.max_episode_steps) {
      this.statusBanner = 'Time up (45s) — Draw';
      this.sound.playRoundOutcome('draw');
      this.roundEndCooldown = 1.4;
    }

    this.emitHud();
  }

  private update(frameDt: number): void {
    this.renderer.updateParticles(frameDt);
    if (this.paused || this.loadingModel) return;

    const fixedDt = this.world.dt;
    this.accumulator = Math.min(this.accumulator + frameDt, fixedDt * 4);
    while (this.accumulator >= fixedDt) {
      this.stepSimulation();
      this.accumulator -= fixedDt;
    }
  }

  private draw(): void {
    const xrayTankId = this.mode === 'human_vs_ai' ? 1 : this.xrayTankIndex;
    const xrayTelemetry =
      this.xrayEnabled && this.world.tanks[xrayTankId]?.alive
        ? extractXRayTelemetry(this.world, xrayTankId)
        : null;

    const alpha =
      this.paused || this.roundEndCooldown > 0
        ? 1.0
        : Math.max(0.0, Math.min(1.0, this.accumulator / this.world.dt));

    const interpolatedTanks: TankState[] = this.world.tanks.map((t, idx) => {
      const prev = this.prevTanks[idx];
      if (!prev || !t.alive) return t;
      return {
        ...t,
        x: prev.x + (t.x - prev.x) * alpha,
        y: prev.y + (t.y - prev.y) * alpha,
        angle: wrapAngle(prev.angle + wrapAngle(t.angle - prev.angle) * alpha),
      };
    });

    const interpolatedBullets: BulletState[] = this.world.bullets.map((b) => {
      const prev = this.prevBullets.get(b);
      if (!prev || prev.bounces !== b.bounces) return b;
      return {
        ...b,
        x: prev.x + (b.x - prev.x) * alpha,
        y: prev.y + (b.y - prev.y) * alpha,
      };
    });

    this.renderer.render(this.world, {
      xrayEnabled: this.xrayEnabled,
      xrayTelemetry,
      player0Label: this.player0Display(),
      player1Label: this.player1Display(),
      interpolatedTanks,
      interpolatedBullets,
    });
  }

  private emitHud(): void {
    const xrayTargetLabel =
      this.mode === 'human_vs_ai'
        ? `${BOT_DISPLAY_NAME[this.bot1Kind]} (Red)`
        : this.xrayTankIndex === 0
          ? `${BOT_DISPLAY_NAME[this.bot0Kind]} (Green)`
          : `${BOT_DISPLAY_NAME[this.bot1Kind]} (Red)`;
    this.onHudUpdate({
      mode: this.mode,
      bot0: this.bot0Kind,
      bot1: this.bot1Kind,
      opponent: this.bot1Kind,
      xrayTankIndex: this.xrayTankIndex,
      paused: this.paused,
      xrayEnabled: this.xrayEnabled,
      soundEnabled: this.sound.isEnabled(),
      score0: this.score0,
      score1: this.score1,
      ammo0: GAME_CONFIG.tank.max_bullets - (this.world.tanks[0]?.activeBullets ?? 0),
      ammo1: GAME_CONFIG.tank.max_bullets - (this.world.tanks[1]?.activeBullets ?? 0),
      maxBullets: GAME_CONFIG.tank.max_bullets,
      seed: this.currentSeed,
      roundTimeSec: this.world.time,
      statusBanner: this.statusBanner,
      probs: this.lastProbs,
      xrayTargetLabel,
    });
  }
}
