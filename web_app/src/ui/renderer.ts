import { type XRayTelemetry } from '../engine/features';
import { type BulletState, PhysicsWorld, type TankState } from '../engine/physics';

export interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  color: string;
  size: number;
}

export class ArenaRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private particles: Particle[] = [];

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Could not acquire 2D canvas context');
    this.ctx = ctx;
  }

  spawnExplosion(x: number, y: number, color: string): void {
    for (let i = 0; i < 24; i++) {
      const ang = (Math.PI * 2 * i) / 24 + (Math.random() - 0.5) * 0.3;
      const spd = 45 + Math.random() * 145;
      const maxLife = 0.35 + Math.random() * 0.35;
      this.particles.push({
        x,
        y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        life: maxLife,
        maxLife,
        color,
        size: 2 + Math.random() * 3.5,
      });
    }
  }

  clearParticles(): void {
    this.particles = [];
  }

  updateParticles(dt: number): void {
    const alive: Particle[] = [];
    for (const p of this.particles) {
      p.life -= dt;
      if (p.life > 0) {
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vx *= 0.94;
        p.vy *= 0.94;
        alive.push(p);
      }
    }
    this.particles = alive;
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

    // 1. Tactical Arena Floor + subtle cell grid
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, world.maze.width, world.maze.height);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    const cs = world.maze.cellSize;
    for (let c = 1; c < world.maze.cols; c++) {
      ctx.beginPath();
      ctx.moveTo(c * cs, 0);
      ctx.lineTo(c * cs, world.maze.height);
      ctx.stroke();
    }
    for (let r = 1; r < world.maze.rows; r++) {
      ctx.beginPath();
      ctx.moveTo(0, r * cs);
      ctx.lineTo(world.maze.width, r * cs);
      ctx.stroke();
    }

    // 2. AI X-Ray Layer (drawn under tanks/bullets or cleanly layered)
    if (options.xrayEnabled && options.xrayTelemetry !== null) {
      this.drawXRayOverlay(ctx, world, options.xrayTelemetry);
    }

    // 3. Thin Maze Walls
    ctx.save();
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = world.config.maze.wall_thickness;
    ctx.lineCap = 'round';
    ctx.shadowColor = 'rgba(56, 189, 248, 0.25)';
    ctx.shadowBlur = 4;
    for (const [x1, y1, x2, y2] of world.maze.segments) {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.restore();

    // 4. Bullets
    const bulletsToDraw = options.interpolatedBullets ?? world.bullets;
    for (const b of bulletsToDraw) {
      const color = b.ownerId === 0 ? '#38bdf8' : '#fb7185';
      const speed = Math.hypot(b.vx, b.vy) || 1;
      const tx = b.x - (b.vx / speed) * 8;
      const ty = b.y - (b.vy / speed) * 8;

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();

      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.arc(b.x, b.y, world.bulletRadius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // 5. Tanks
    const tanksToDraw = options.interpolatedTanks ?? world.tanks;
    for (const tank of tanksToDraw) {
      if (!tank.alive) continue;
      const isP0 = tank.tankId === 0;
      this.drawTank(
        ctx,
        tank,
        world.config.tank.length,
        world.config.tank.width,
        world.config.tank.barrel_length,
        isP0 ? '#0ea5e9' : '#f43f5e',
        isP0 ? '#38bdf8' : '#fda4af',
        isP0 ? options.player0Label : options.player1Label,
      );
    }

    // 6. Explosion Particles
    for (const p of this.particles) {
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
    bodyColor: string,
    accentColor: string,
    tag: string,
  ): void {
    ctx.save();
    ctx.translate(tank.x, tank.y);

    // Subtle label above tank
    ctx.fillStyle = 'rgba(226, 232, 240, 0.78)';
    ctx.font = '600 10px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(tag, 0, -width * 0.88);

    ctx.rotate(tank.angle);

    // Treads
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(-length * 0.5, -width * 0.52, length, 4.5);
    ctx.fillRect(-length * 0.5, width * 0.52 - 4.5, length, 4.5);

    // Chassis
    ctx.fillStyle = bodyColor;
    ctx.strokeStyle = accentColor;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(-length * 0.46, -width * 0.42, length * 0.92, width * 0.84, 4);
    ctx.fill();
    ctx.stroke();

    // Barrel
    ctx.fillStyle = '#e2e8f0';
    ctx.fillRect(2, -2.5, barrelLen - 2, 5);

    // Turret cap
    ctx.fillStyle = accentColor;
    ctx.beginPath();
    ctx.arc(0, 0, width * 0.27, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  private drawXRayOverlay(
    ctx: CanvasRenderingContext2D,
    world: PhysicsWorld,
    telemetry: XRayTelemetry,
  ): void {
    const tank = world.tanks[telemetry.tankId];
    if (!tank || !tank.alive) return;

    // 1. 12 Wall-sensor rays
    for (const r of telemetry.wallRays) {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.18)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(r.x1, r.y1);
      ctx.lineTo(r.x2, r.y2);
      ctx.stroke();

      ctx.fillStyle = 'rgba(56, 189, 248, 0.5)';
      ctx.beginPath();
      ctx.arc(r.x2, r.y2, 2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 2. 3 Bounce Aim Rays (turns red on enemy lock, amber on self-threat)
    for (let i = 0; i < telemetry.bounceRays.length; i++) {
      const trace = telemetry.bounceRays[i];
      if (trace.points.length < 2) continue;

      let stroke = 'rgba(148, 163, 184, 0.34)';
      let width = i === 0 ? 1.8 : 1.1;
      if (trace.hitEnemy === 1) {
        stroke = 'rgba(239, 68, 68, 0.92)';
        width = i === 0 ? 2.6 : 2.0;
      } else if (trace.hitSelf === 1) {
        stroke = 'rgba(245, 158, 11, 0.82)';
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
        ctx.fillStyle = '#ef4444';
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
      ctx.strokeStyle = '#10b981';
      ctx.fillStyle = '#10b981';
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
        ? `rgba(249, 115, 22, ${0.6 + 0.4 * pulse})`
        : 'rgba(250, 204, 21, 0.45)';
      ctx.lineWidth = item.approaching ? 2.2 : 1.3;
      ctx.beginPath();
      ctx.arc(b.x, b.y, 10 + (item.approaching ? 3 * pulse : 0), 0, Math.PI * 2);
      ctx.stroke();

      // Predicted trajectory stub
      ctx.strokeStyle = item.approaching ? 'rgba(249, 115, 22, 0.45)' : 'rgba(250, 204, 21, 0.25)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(b.x, b.y);
      ctx.lineTo(b.x + b.vx * 0.28, b.y + b.vy * 0.28);
      ctx.stroke();
      ctx.restore();
    }

    // 5. 1-2 Bounce Predictive Escape Arrow (magenta when dodging)
    if (telemetry.dodgeVector && telemetry.dodgeVector.urgency > 0.12) {
      const len = 26 + telemetry.dodgeVector.urgency * 14;
      const ex = tank.x + telemetry.dodgeVector.x * len;
      const ey = tank.y + telemetry.dodgeVector.y * len;
      const ang = Math.atan2(telemetry.dodgeVector.y, telemetry.dodgeVector.x);

      ctx.save();
      ctx.strokeStyle = '#e879f9';
      ctx.fillStyle = '#e879f9';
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
