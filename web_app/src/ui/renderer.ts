import { type XRayTelemetry } from '../engine/features';
import { type BulletState, PhysicsWorld, type TankState } from '../engine/physics';

export interface Particle {
  kind: 'shard' | 'spark' | 'smoke';
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  color: string;
  size: number;
  angle?: number;
  vAngle?: number;
  growRate?: number;
}

export interface TreadMark {
  x: number;
  y: number;
  angle: number;
  life: number;
  maxLife: number;
}

interface TankPalette {
  light: string;
  mid: string;
  dark: string;
  tread: string;
  turretLight: string;
  outline: string;
}

const CLASSIC_TANK_PALETTES: readonly [TankPalette, TankPalette] = [
  {
    light: '#47f447',
    mid: '#1ce01c',
    dark: '#0ea80e',
    tread: '#0c8a0c',
    turretLight: '#7dff7d',
    outline: '#111111',
  },
  {
    light: '#ff4d4d',
    mid: '#e61919',
    dark: '#b30f0f',
    tread: '#960b0b',
    turretLight: '#ff7a7a',
    outline: '#111111',
  },
];

export class ArenaRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private particles: Particle[] = [];
  private treadMarks: TreadMark[] = [];
  private lastTankPos = new Map<number, { x: number; y: number }>();
  private ditherPattern: CanvasPattern | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Could not acquire 2D canvas context');
    this.ctx = ctx;
  }

  private getDitherPattern(): CanvasPattern | null {
    if (this.ditherPattern) return this.ditherPattern;
    if (typeof document === 'undefined') return null;
    const tile = document.createElement('canvas');
    tile.width = 4;
    tile.height = 4;
    const tctx = tile.getContext('2d');
    if (!tctx) return null;

    tctx.fillStyle = '#d7d7d7';
    tctx.fillRect(0, 0, 4, 4);

    tctx.fillStyle = '#cdcdcd';
    tctx.fillRect(0, 0, 1, 1);
    tctx.fillRect(2, 2, 1, 1);

    tctx.fillStyle = '#e1e1e1';
    tctx.fillRect(2, 0, 1, 1);
    tctx.fillRect(0, 2, 1, 1);

    this.ditherPattern = this.ctx.createPattern(tile, 'repeat');
    return this.ditherPattern;
  }

  spawnExplosion(x: number, y: number, color: string): void {
    // 1. Tumbling tank-colored hull shards
    for (let i = 0; i < 8; i++) {
      const ang = (Math.PI * 2 * i) / 8 + (Math.random() - 0.5) * 0.45;
      const spd = 65 + Math.random() * 125;
      const maxLife = 0.45 + Math.random() * 0.25;
      this.particles.push({
        kind: 'shard',
        x,
        y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        life: maxLife,
        maxLife,
        color,
        size: 4.5 + Math.random() * 3.5,
        angle: Math.random() * Math.PI * 2,
        vAngle: (Math.random() - 0.5) * 16,
      });
    }

    // 2. Bright orange/yellow blast sparks
    const sparkColors = ['#ff9f1c', '#fde047'];
    for (let i = 0; i < 10; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 80 + Math.random() * 165;
      const maxLife = 0.24 + Math.random() * 0.22;
      this.particles.push({
        kind: 'spark',
        x,
        y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        life: maxLife,
        maxLife,
        color: sparkColors[i % sparkColors.length],
        size: 2.2 + Math.random() * 2.5,
      });
    }

    // 3. Expanding dark-grey smoke puffs
    const smokeColors = ['#4b5563', '#6b7280'];
    for (let i = 0; i < 10; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 14 + Math.random() * 48;
      const maxLife = 0.50 + Math.random() * 0.35;
      this.particles.push({
        kind: 'smoke',
        x: x + (Math.random() - 0.5) * 8,
        y: y + (Math.random() - 0.5) * 8,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        life: maxLife,
        maxLife,
        color: smokeColors[i % smokeColors.length],
        size: 5 + Math.random() * 4,
        growRate: 18,
      });
    }
  }

  clearParticles(): void {
    this.particles = [];
    this.treadMarks = [];
    this.lastTankPos.clear();
  }

  updateParticles(dt: number): void {
    const alive: Particle[] = [];
    for (const p of this.particles) {
      p.life -= dt;
      if (p.life > 0) {
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        const drag = p.kind === 'smoke' ? 0.90 : 0.94;
        p.vx *= drag;
        p.vy *= drag;
        if (p.angle !== undefined && p.vAngle !== undefined) {
          p.angle += p.vAngle * dt;
        }
        if (p.growRate !== undefined) {
          p.size += p.growRate * dt;
        }
        alive.push(p);
      }
    }
    this.particles = alive;

    const aliveMarks: TreadMark[] = [];
    for (const m of this.treadMarks) {
      m.life -= dt;
      if (m.life > 0) {
        aliveMarks.push(m);
      }
    }
    this.treadMarks = aliveMarks;
  }

  private ensureSize(worldWidth: number, worldHeight: number): number {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(worldWidth * dpr);
    const targetH = Math.round(worldHeight * dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
    return dpr;
  }

  render(
    world: PhysicsWorld,
    options: {
      xrayEnabled: boolean;
      xrayTelemetry: XRayTelemetry | null;
      player0Label: string;
      player1Label: string;
      interpolatedTanks?: TankState[];
      interpolatedBullets?: BulletState[];
    },
  ): void {
    const dpr = this.ensureSize(world.maze.width, world.maze.height);
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);

    // 1. Classic Light-Grey Arena Floor with Deterministic Shaded Dithered Cells
    ctx.fillStyle = '#e6e6e6';
    ctx.fillRect(0, 0, world.maze.width, world.maze.height);

    const cs = world.maze.cellSize;
    const dither = this.getDitherPattern();
    ctx.fillStyle = dither ?? '#d8d8d8';
    for (let r = 0; r < world.maze.rows; r++) {
      for (let c = 0; c < world.maze.cols; c++) {
        const h =
          Math.imul(
            world.maze.seed ^ Math.imul(r + 1, 374761393) ^ Math.imul(c + 1, 668265263),
            1274126177,
          ) >>> 0;
        if (h % 100 < 46) {
          ctx.fillRect(c * cs, r * cs, cs, cs);
        }
      }
    }

    // 2. Subtle Tank Tread Marks
    const tanksToDraw = options.interpolatedTanks ?? world.tanks;
    for (const tank of tanksToDraw) {
      if (!tank.alive) continue;
      const prev = this.lastTankPos.get(tank.tankId);
      if (!prev) {
        this.lastTankPos.set(tank.tankId, { x: tank.x, y: tank.y });
      } else if (Math.hypot(tank.x - prev.x, tank.y - prev.y) >= 5.5) {
        this.lastTankPos.set(tank.tankId, { x: tank.x, y: tank.y });
        this.treadMarks.push({
          x: tank.x,
          y: tank.y,
          angle: tank.angle,
          life: 2.0,
          maxLife: 2.0,
        });
        if (this.treadMarks.length > 160) {
          this.treadMarks.shift();
        }
      }
    }

    const trackOffset = world.config.tank.width * 0.38;
    for (const m of this.treadMarks) {
      const alpha = Math.max(0, m.life / m.maxLife);
      ctx.save();
      ctx.translate(m.x, m.y);
      ctx.rotate(m.angle);
      ctx.fillStyle = `rgba(75, 75, 75, ${(0.14 * alpha).toFixed(3)})`;
      ctx.fillRect(-1.5, -trackOffset - 1.5, 3.0, 3.0);
      ctx.fillRect(-1.5, trackOffset - 1.5, 3.0, 3.0);
      ctx.restore();
    }

    // 3. AI X-Ray Layer (under walls/tanks for clean readability)
    if (options.xrayEnabled && options.xrayTelemetry !== null) {
      this.drawXRayOverlay(ctx, world, options.xrayTelemetry);
    }

    // 4. Classic Bold Flat-Grey Maze Walls (with crisp inset outer frame)
    const wallW = Math.max(5.5, world.config.maze.wall_thickness + 1.5);
    ctx.save();
    ctx.lineCap = 'square';
    ctx.lineJoin = 'miter';
    ctx.shadowBlur = 0;
    ctx.lineWidth = wallW;

    // Subtle ground contact shadow
    ctx.save();
    ctx.translate(1.5, 1.5);
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.11)';
    for (const [x1, y1, x2, y2] of world.maze.segments) {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.restore();

    // Crisp solid grey interior & outer walls
    ctx.strokeStyle = '#636363';
    for (const [x1, y1, x2, y2] of world.maze.segments) {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.strokeRect(
      wallW / 2,
      wallW / 2,
      world.maze.width - wallW,
      world.maze.height - wallW,
    );
    ctx.restore();

    // 5. Classic Solid Black Bullets
    const bulletsToDraw = options.interpolatedBullets ?? world.bullets;
    for (const b of bulletsToDraw) {
      const speed = Math.hypot(b.vx, b.vy) || 1;
      const tx = b.x - (b.vx / speed) * 6;
      const ty = b.y - (b.vy / speed) * 6;

      // Ground shadow
      ctx.fillStyle = 'rgba(0, 0, 0, 0.16)';
      ctx.beginPath();
      ctx.arc(b.x + 1.0, b.y + 1.2, world.bulletRadius, 0, Math.PI * 2);
      ctx.fill();

      // Short dark motion stub
      ctx.strokeStyle = 'rgba(20, 20, 20, 0.16)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();

      // Solid black sphere + subtle specular highlight
      ctx.fillStyle = '#151515';
      ctx.beginPath();
      ctx.arc(b.x, b.y, world.bulletRadius, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = 'rgba(255, 255, 255, 0.50)';
      ctx.beginPath();
      ctx.arc(b.x - 1.1, b.y - 1.1, 1.0, 0, Math.PI * 2);
      ctx.fill();
    }

    // 6. Iconic Classic Green & Red Vector Tanks
    for (const tank of tanksToDraw) {
      if (!tank.alive) continue;
      const isP0 = tank.tankId === 0;
      this.drawTank(
        ctx,
        tank,
        world.config.tank.length,
        world.config.tank.width,
        world.config.tank.barrel_length,
        isP0 ? CLASSIC_TANK_PALETTES[0] : CLASSIC_TANK_PALETTES[1],
        isP0 ? options.player0Label : options.player1Label,
      );
    }

    // 7. Multi-Layer Explosion Particles (Smoke -> Shards -> Sparks)
    for (const p of this.particles) {
      if (p.kind !== 'smoke') continue;
      const alpha = Math.max(0, p.life / p.maxLife);
      ctx.globalAlpha = 0.55 * alpha;
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fill();
    }

    for (const p of this.particles) {
      if (p.kind !== 'shard') continue;
      const alpha = Math.max(0, p.life / p.maxLife);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.translate(p.x, p.y);
      ctx.rotate(p.angle ?? 0);
      ctx.fillStyle = p.color;
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 1;
      ctx.fillRect(-p.size * 0.6, -p.size * 0.38, p.size * 1.2, p.size * 0.76);
      ctx.strokeRect(-p.size * 0.6, -p.size * 0.38, p.size * 1.2, p.size * 0.76);
      ctx.restore();
    }

    for (const p of this.particles) {
      if (p.kind !== 'spark') continue;
      const alpha = Math.max(0, p.life / p.maxLife);
      ctx.globalAlpha = alpha;
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size * alpha, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.globalAlpha = 1;
    ctx.restore();
  }

  private drawTank(
    ctx: CanvasRenderingContext2D,
    tank: TankState,
    length: number,
    width: number,
    barrelLen: number,
    palette: TankPalette,
    tag: string,
  ): void {
    ctx.save();
    ctx.translate(tank.x, tank.y);

    // 1. Crisp readable mini label above tank (dark text + white halo)
    ctx.font = '700 10px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.strokeText(tag, 0, -width * 0.90);
    ctx.fillStyle = '#1e293b';
    ctx.fillText(tag, 0, -width * 0.90);

    // 2. Ground drop shadow in world space (+2.0, +2.4)
    ctx.save();
    ctx.translate(2.0, 2.4);
    ctx.rotate(tank.angle);
    ctx.fillStyle = 'rgba(0, 0, 0, 0.20)';
    ctx.fillRect(-length * 0.5, -width * 0.5, length, width);
    ctx.fillRect(0, -2.8, barrelLen, 5.6);
    ctx.restore();

    // 3. Rotate to tank heading
    ctx.rotate(tank.angle);

    const halfL = length * 0.5;
    const halfW = width * 0.5;
    const trackH = 4.2;

    // 4a. Top and bottom tread strips
    ctx.fillStyle = palette.tread;
    ctx.fillRect(-halfL, -halfW, length, trackH);
    ctx.fillRect(-halfL, halfW - trackH, length, trackH);

    // Subtle vertical tread notches
    ctx.fillStyle = 'rgba(0, 0, 0, 0.35)';
    for (let tx = -halfL + 3.5; tx < halfL - 2; tx += 5) {
      ctx.fillRect(tx, -halfW, 1.3, trackH);
      ctx.fillRect(tx, halfW - trackH, 1.3, trackH);
    }

    // 4b. Center rectangular hull with diagonal shading
    const hullGrad = ctx.createLinearGradient(-halfL, -halfW, halfL, halfW);
    hullGrad.addColorStop(0, palette.light);
    hullGrad.addColorStop(0.55, palette.mid);
    hullGrad.addColorStop(1, palette.dark);
    ctx.fillStyle = hullGrad;
    ctx.fillRect(-halfL, -halfW + trackH, length, width - trackH * 2);

    // Inner track seam lines
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-halfL, -halfW + trackH);
    ctx.lineTo(halfL, -halfW + trackH);
    ctx.moveTo(-halfL, halfW - trackH);
    ctx.lineTo(halfL, halfW - trackH);
    ctx.stroke();

    // Crisp outer black hull outline
    ctx.strokeStyle = palette.outline;
    ctx.lineWidth = 1.8;
    ctx.strokeRect(-halfL, -halfW, length, width);

    // 5. Same-color gun barrel with top highlight & black outline
    ctx.fillStyle = palette.mid;
    ctx.fillRect(0, -2.8, barrelLen, 5.6);
    ctx.fillStyle = palette.light;
    ctx.fillRect(1, -2.0, Math.max(0, barrelLen - 2), 1.5);
    ctx.strokeStyle = palette.outline;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(0, -2.8, barrelLen, 5.6);

    // 6. Circular turret dome with off-center specular gradient & black outline
    const turretR = width * 0.31;
    const domeGrad = ctx.createRadialGradient(-2.2, -2.2, 0.8, 0, 0, turretR);
    domeGrad.addColorStop(0, palette.turretLight);
    domeGrad.addColorStop(0.55, palette.mid);
    domeGrad.addColorStop(1, palette.dark);
    ctx.fillStyle = domeGrad;
    ctx.beginPath();
    ctx.arc(0, 0, turretR, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = palette.outline;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.restore();
  }

  private drawXRayOverlay(
    ctx: CanvasRenderingContext2D,
    world: PhysicsWorld,
    telemetry: XRayTelemetry,
  ): void {
    const tank = world.tanks[telemetry.tankId];
    if (!tank || !tank.alive) return;

    // 1. 12 Wall-sensor rays (high-contrast sky blue on light floor)
    for (const r of telemetry.wallRays) {
      ctx.strokeStyle = 'rgba(2, 132, 199, 0.28)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(r.x1, r.y1);
      ctx.lineTo(r.x2, r.y2);
      ctx.stroke();

      ctx.fillStyle = 'rgba(2, 132, 199, 0.72)';
      ctx.beginPath();
      ctx.arc(r.x2, r.y2, 2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 2. 3 Bounce Aim Rays (turns red on enemy lock, amber on self-threat)
    for (let i = 0; i < telemetry.bounceRays.length; i++) {
      const trace = telemetry.bounceRays[i];
      if (trace.points.length < 2) continue;

      let stroke = 'rgba(71, 85, 105, 0.44)';
      let width = i === 0 ? 1.8 : 1.1;
      if (trace.hitEnemy === 1) {
        stroke = 'rgba(220, 38, 38, 0.94)';
        width = i === 0 ? 2.6 : 2.0;
      } else if (trace.hitSelf === 1) {
        stroke = 'rgba(217, 119, 6, 0.92)';
        width = 2.0;
      }

      ctx.save();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.setLineDash(i === 0 ? [] : [5, 4]);
      ctx.beginPath();
      ctx.moveTo(trace.points[0].x, trace.points[0].y);
      for (let p = 1; p < trace.points.length; p++) {
        ctx.lineTo(trace.points[p].x, trace.points[p].y);
      }
      ctx.stroke();

      if (trace.hitEnemy === 1) {
        const endPt = trace.points[trace.points.length - 1];
        ctx.fillStyle = '#dc2626';
        ctx.beginPath();
        ctx.arc(endPt.x, endPt.y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 3. BFS/A* Direction Arrow
    if (telemetry.bfsDir && (telemetry.bfsDir.x !== 0 || telemetry.bfsDir.y !== 0)) {
      const len = 32;
      const ex = tank.x + telemetry.bfsDir.x * len;
      const ey = tank.y + telemetry.bfsDir.y * len;
      const ang = Math.atan2(telemetry.bfsDir.y, telemetry.bfsDir.x);

      ctx.save();
      ctx.strokeStyle = '#059669';
      ctx.fillStyle = '#059669';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(tank.x, tank.y);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 8 * Math.cos(ang - 0.5), ey - 8 * Math.sin(ang - 0.5));
      ctx.lineTo(ex - 8 * Math.cos(ang + 0.5), ey - 8 * Math.sin(ang + 0.5));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // 4. Top 4 Dangerous Bullets Warning Rings
    const pulse = 0.5 + 0.5 * Math.sin(performance.now() * 0.012);
    for (const item of telemetry.dangerBullets) {
      const b = item.bullet;
      ctx.save();
      ctx.strokeStyle = item.approaching
        ? `rgba(234, 88, 12, ${0.65 + 0.35 * pulse})`
        : 'rgba(202, 138, 4, 0.55)';
      ctx.lineWidth = item.approaching ? 2.2 : 1.3;
      ctx.beginPath();
      ctx.arc(b.x, b.y, 10 + (item.approaching ? 3 * pulse : 0), 0, Math.PI * 2);
      ctx.stroke();

      // Predicted trajectory stub
      ctx.strokeStyle = item.approaching ? 'rgba(234, 88, 12, 0.55)' : 'rgba(202, 138, 4, 0.30)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(b.x, b.y);
      ctx.lineTo(b.x + b.vx * 0.28, b.y + b.vy * 0.28);
      ctx.stroke();
      ctx.restore();
    }

    // 5. 1-2 Bounce Predictive Escape Arrow (deep magenta when dodging)
    if (telemetry.dodgeVector && telemetry.dodgeVector.urgency > 0.12) {
      const len = 26 + telemetry.dodgeVector.urgency * 14;
      const ex = tank.x + telemetry.dodgeVector.x * len;
      const ey = tank.y + telemetry.dodgeVector.y * len;
      const ang = Math.atan2(telemetry.dodgeVector.y, telemetry.dodgeVector.x);

      ctx.save();
      ctx.strokeStyle = '#a21caf';
      ctx.fillStyle = '#a21caf';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(tank.x, tank.y);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 7 * Math.cos(ang - 0.5), ey - 7 * Math.sin(ang - 0.5));
      ctx.lineTo(ex - 7 * Math.cos(ang + 0.5), ey - 7 * Math.sin(ang + 0.5));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  }
}
