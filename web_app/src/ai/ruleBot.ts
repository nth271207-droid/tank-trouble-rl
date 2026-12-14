import { Mulberry32 } from '../engine/maze';
import { PhysicsWorld, rayNearestWall, wrapAngle } from '../engine/physics';
import type { ActionProbabilities } from './mlpInference';

export class RuleBasedBot {
  private rng: Mulberry32;
  private posHistory: Array<[number, number]> = [];
  private readonly maxHist = 20;
  private unstuckSteps = 0;
  private unstuckTurn = 0;
  private lastMove = 1;
  private aimStallTicks = 0;
  private aimCooldownTicks = 0;
  private lastAimTurn = 1;
  private aimOscCount = 0;
  private stationaryTicks = 0;

  constructor(seed: number = 0) {
    this.rng = new Mulberry32(seed);
  }

  reset(seed?: number): void {
    if (seed !== undefined) {
      this.rng = new Mulberry32(seed);
    }
    this.posHistory = [];
    this.unstuckSteps = 0;
    this.unstuckTurn = 0;
    this.lastMove = 1;
    this.aimStallTicks = 0;
    this.aimCooldownTicks = 0;
    this.lastAimTurn = 1;
    this.aimOscCount = 0;
    this.stationaryTicks = 0;
  }

  private computeDodgeVector(
    world: PhysicsWorld,
    tankId: number,
  ): [number, number, number] {
    const selfTank = world.tanks[tankId];
    const walls = world.maze.segments;
    let dodgeX = 0.0;
    let dodgeY = 0.0;
    let maxUrgency = 0.0;

    for (const b of world.bullets) {
      if (b.ownerId === tankId && b.bounces === 0 && b.age < world.selfImmunityTime) {
        continue;
      }

      const rx = b.x - selfTank.x;
      const ry = b.y - selfTank.y;
      const dist = Math.hypot(rx, ry);
      if (dist > 220.0 || dist <= 1e-6) continue;

      const wallHit = rayNearestWall(
        b.x,
        b.y,
        -rx / dist,
        -ry / dist,
        dist,
        walls,
        -1,
        world.eps,
      );
      if (wallHit.hit && wallHit.t < dist - 2.0) continue;

      const vSq = b.vx * b.vx + b.vy * b.vy;
      if (vSq <= 1e-6) continue;
      const dot = rx * b.vx + ry * b.vy;
      const tCpa = Math.min(0.9, Math.max(0.0, -dot / vSq));
      const cx = rx + b.vx * tCpa;
      const cy = ry + b.vy * tCpa;
      const cpaDist = Math.hypot(cx, cy);

      const dangerRadius = world.hitRadius + 18.0;
      if (cpaDist < dangerRadius) {
        let px: number;
        let py: number;
        if (cpaDist > 1e-3) {
          px = -cx / cpaDist;
          py = -cy / cpaDist;
        } else {
          const speed = Math.sqrt(vSq);
          px = -b.vy / speed;
          py = b.vx / speed;
        }
        const weight = 1.0 / ((tCpa + 0.08) * (cpaDist + 4.0));
        dodgeX += px * weight;
        dodgeY += py * weight;
        if (weight > maxUrgency) maxUrgency = weight;
      }
    }

    if (maxUrgency > 0.0) {
      for (const angDeg of [0, 90, 180, 270]) {
        const ang = (angDeg * Math.PI) / 180.0;
        const wx = Math.cos(ang);
        const wy = Math.sin(ang);
        const wallHit = rayNearestWall(
          selfTank.x,
          selfTank.y,
          wx,
          wy,
          world.tankRadius + 10.0,
          walls,
          -1,
          world.eps,
        );
        if (wallHit.hit && wallHit.t < world.tankRadius + 8.0) {
          const wPush = 0.03 / Math.max(1.0, wallHit.t - world.tankRadius + 2.0);
          dodgeX -= wx * wPush;
          dodgeY -= wy * wPush;
        }
      }
    }

    return [dodgeX, dodgeY, Math.hypot(dodgeX, dodgeY)];
  }

  private steerTowardWorldVec(
    tankAngle: number,
    vx: number,
    vy: number,
    allowReverse: boolean = false,
  ): [number, number] {
    const desiredAngle = Math.atan2(vy, vx);
    const diffFwd = wrapAngle(desiredAngle - tankAngle);
    if (allowReverse) {
      const diffBwd = wrapAngle(desiredAngle - (tankAngle + Math.PI));
      if (Math.abs(diffBwd) + 0.25 < Math.abs(diffFwd)) {
        const turnAct = diffBwd > 0.12 ? 2 : diffBwd < -0.12 ? 0 : 1;
        return [0, turnAct];
      }
    }
    const turnAct = diffFwd > 0.1 ? 2 : diffFwd < -0.1 ? 0 : 1;
    const moveAct = Math.abs(diffFwd) < 1.15 ? 2 : 1;
    return [moveAct, turnAct];
  }

  private findBestAimAngle(world: PhysicsWorld, tankId: number): number | null {
    const res = world.scanBestBounceShotFromTank(tankId, 520.0);
    if (res.found !== 1) return null;

    const guardRad = (4.0 * Math.PI) / 180.0;
    const rl = world.castBounceRayFromTank(tankId, res.relRad - guardRad);
    const rr = world.castBounceRayFromTank(tankId, res.relRad + guardRad);
    if (rl.hitSelf !== 0 || rr.hitSelf !== 0) return null;

    if (res.bounces >= 1) {
      const selfTank = world.tanks[tankId];
      const aimAngle = selfTank.angle + res.relRad;
      const fw = rayNearestWall(
        selfTank.x,
        selfTank.y,
        Math.cos(aimAngle),
        Math.sin(aimAngle),
        world.tankRadius + 14.0,
        world.maze.segments,
        -1,
        world.eps,
      );
      if (fw.hit && fw.t < world.tankRadius + 10.0) return null;
    }

    return res.relRad;
  }

  act(world: PhysicsWorld, tankId: number): [number, number, number] {
    const selfTank = world.tanks[tankId];
    if (!selfTank.alive) return [1, 1, 0];

    const enemyTank = world.tanks.length >= 2 ? world.tanks[1 - tankId] : null;

    this.posHistory.push([selfTank.x, selfTank.y]);
    if (this.posHistory.length > this.maxHist) {
      this.posHistory.shift();
    }

    if (this.unstuckSteps > 0) {
      this.unstuckSteps--;
      this.lastMove = 0;
      return [0, this.unstuckTurn, 0];
    }

    if (this.posHistory.length === this.maxHist) {
      const [ox, oy] = this.posHistory[0];
      const moved = Math.hypot(selfTank.x - ox, selfTank.y - oy);
      if (moved < 3.0) {
        this.stationaryTicks += 1;
      } else {
        this.stationaryTicks = 0;
      }

      if (this.lastMove !== 1 && moved < 3.0) {
        this.unstuckSteps = 10;
        this.unstuckTurn = this.rng.nextInt(2) === 0 ? 2 : 0;
        this.posHistory = [];
        this.stationaryTicks = 0;
        this.aimStallTicks = 0;
        this.aimOscCount = 0;
        this.lastAimTurn = 1;
        this.lastMove = 0;
        return [0, this.unstuckTurn, 0];
      }

      if (this.stationaryTicks >= 25) {
        this.unstuckSteps = 10;
        this.unstuckTurn = this.rng.nextInt(2) === 0 ? 2 : 0;
        this.aimCooldownTicks = 18;
        this.posHistory = [];
        this.stationaryTicks = 0;
        this.aimStallTicks = 0;
        this.aimOscCount = 0;
        this.lastAimTurn = 1;
        this.lastMove = 0;
        return [0, this.unstuckTurn, 0];
      }
    }

    // 1. Safe Fire evaluation
    const canFire =
      selfTank.activeBullets < world.maxBullets && selfTank.fireCooldownTimer <= 1e-9;
    let fireAct = 0;
    if (canFire && enemyTank !== null && enemyTank.alive) {
      const r0 = world.castBounceRayFromTank(tankId, 0.0);
      if (r0.hitEnemy === 1 && r0.hitSelf === 0 && r0.numBounces <= 2 && r0.totalDist < 520.0) {
        const rl = world.castBounceRayFromTank(tankId, (-4.0 * Math.PI) / 180.0);
        const rr = world.castBounceRayFromTank(tankId, (4.0 * Math.PI) / 180.0);
        if (rl.hitSelf === 0 && rr.hitSelf === 0) {
          if (r0.numBounces === 0) {
            fireAct = 1;
          } else {
            const fw = rayNearestWall(
              selfTank.x,
              selfTank.y,
              Math.cos(selfTank.angle),
              Math.sin(selfTank.angle),
              world.tankRadius + 14.0,
              world.maze.segments,
              -1,
              world.eps,
            );
            if (!fw.hit || fw.t >= world.tankRadius + 10.0) {
              fireAct = 1;
            }
          }
        }
      }
    }

    if (fireAct === 1) {
      this.aimStallTicks = 0;
      this.aimOscCount = 0;
      this.lastAimTurn = 1;
      this.stationaryTicks = 0;
    }

    // 2. Potential-Field Bullet Dodge
    const [dodgeX, dodgeY, dodgeMag] = this.computeDodgeVector(world, tankId);
    if (dodgeMag > 0.04) {
      this.aimStallTicks = 0;
      this.aimOscCount = 0;
      this.lastAimTurn = 1;
      const [moveAct, turnAct] = this.steerTowardWorldVec(
        selfTank.angle,
        dodgeX,
        dodgeY,
        true,
      );
      this.lastMove = moveAct;
      return [moveAct, turnAct, fireAct];
    }

    // 3. Bounce-Raycast Aim Lock
    if (this.aimCooldownTicks > 0) {
      this.aimCooldownTicks--;
    } else if (canFire && enemyTank !== null && enemyTank.alive) {
      const bestRel = this.findBestAimAngle(world, tankId);
      if (bestRel !== null) {
        const turnAct = bestRel > 0.06 ? 2 : bestRel < -0.06 ? 0 : 1;
        if (turnAct === 1 && fireAct === 0) {
          this.aimCooldownTicks = 10;
        } else {
          if (
            fireAct === 0 &&
            turnAct !== 1 &&
            this.lastAimTurn !== 1 &&
            turnAct === 2 - this.lastAimTurn
          ) {
            this.aimOscCount += 1;
          }
          if (turnAct !== 1) {
            this.lastAimTurn = turnAct;
          }

          let moveAct = 1;
          if (Math.abs(bestRel) < 0.25) {
            moveAct = 1;
          } else {
            const [bfsDx, bfsDy] = world.maze.getBfsDirection(
              selfTank.x,
              selfTank.y,
              enemyTank.x,
              enemyTank.y,
            );
            const fwdDot = bfsDx * Math.cos(selfTank.angle) + bfsDy * Math.sin(selfTank.angle);
            moveAct = fwdDot > 0.35 ? 2 : 1;
          }

          if (moveAct === 1 && fireAct === 0) {
            this.aimStallTicks += 1;
          } else {
            this.aimStallTicks = 0;
          }

          if (this.aimOscCount >= 2 || this.aimStallTicks >= 14) {
            this.aimCooldownTicks = 16;
          } else {
            this.lastMove = moveAct;
            return [moveAct, turnAct, fireAct];
          }
        }
      }
    }

    this.aimStallTicks = 0;
    this.aimOscCount = 0;
    this.lastAimTurn = 1;

    // 4. BFS Pathfinding Navigation with doorway smoothing
    if (enemyTank !== null && enemyTank.alive) {
      const [sr, sc] = world.maze.worldToCell(selfTank.x, selfTank.y);
      const [tr, tc] = world.maze.worldToCell(enemyTank.x, enemyTank.y);
      const srcIdx = world.maze.cellIndex(sr, sc);
      const dstIdx = world.maze.cellIndex(tr, tc);

      let navDx: number;
      let navDy: number;
      if (srcIdx === dstIdx) {
        navDx = enemyTank.x - selfTank.x;
        navDy = enemyTank.y - selfTank.y;
      } else {
        const nextIdx = world.maze.getNextCell(srcIdx, dstIdx);
        const [nr, nc] = world.maze.indexToRc(nextIdx);
        let [tx, ty] = world.maze.cellCenter(nr, nc);
        let vx = tx - selfTank.x;
        let vy = ty - selfTank.y;
        const distNext = Math.hypot(vx, vy);
        if (distNext > 1e-6) {
          const hitW = rayNearestWall(
            selfTank.x,
            selfTank.y,
            vx / distNext,
            vy / distNext,
            distNext,
            world.maze.segments,
            -1,
            world.eps,
          );
          if (hitW.hit && hitW.t < distNext - 2.0) {
            const [cx, cy] = world.maze.cellCenter(sr, sc);
            tx = 0.5 * (cx + tx);
            ty = 0.5 * (cy + ty);
            vx = tx - selfTank.x;
            vy = ty - selfTank.y;
          }
        }
        navDx = vx;
        navDy = vy;
      }

      if (Math.hypot(navDx, navDy) > 1e-6) {
        const [moveAct, turnAct] = this.steerTowardWorldVec(
          selfTank.angle,
          navDx,
          navDy,
          false,
        );
        this.lastMove = moveAct;
        return [moveAct, turnAct, fireAct];
      }
    }

    this.lastMove = 1;
    return [1, 1, fireAct];
  }

  actWithProbs(
    world: PhysicsWorld,
    tankId: number,
  ): { action: [number, number, number]; probs: ActionProbabilities } {
    const action = this.act(world, tankId);
    const move: [number, number, number] = [0, 0, 0];
    const turn: [number, number, number] = [0, 0, 0];
    const fire: [number, number] = [0, 0];
    move[action[0]] = 1;
    turn[action[1]] = 1;
    fire[action[2]] = 1;
    return { action, probs: { move, turn, fire } };
  }
}
