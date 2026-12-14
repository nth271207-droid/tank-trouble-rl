import { Mulberry32 } from '../engine/maze';
import { PhysicsWorld, rayNearestWall, wrapAngle } from '../engine/physics';
import type { ActionProbabilities } from './mlpInference';

export class LaikaBot {
  private rng: Mulberry32;
  private posHistory: Array<[number, number]> = [];
  private readonly maxHist = 20;
  private unstuckSteps = 0;
  private unstuckTurn = 0;
  private lastMove = 1;
  private prevEnemyPos: [number, number] | null = null;
  private enemyVel: [number, number] = [0.0, 0.0];
  private aimStallTicks = 0;
  private aimCooldownTicks = 0;
  private lastAimTurn = 1;
  private aimOscCount = 0;
  private stationaryTicks = 0;
  private dodging = false;
  private smoothDodgeX = 0.0;
  private smoothDodgeY = 0.0;
  private dodgeDirMove = 1;
  private dodgeCommitTicks = 0;
  private inAimLock = false;
  private scootTicks = 0;
  private scootDx = 0.0;
  private scootDy = 0.0;
  private scootMove = 1;
  private committedMove = 1;
  private moveHoldTicks = 0;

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
    this.prevEnemyPos = null;
    this.enemyVel = [0.0, 0.0];
    this.aimStallTicks = 0;
    this.aimCooldownTicks = 0;
    this.lastAimTurn = 1;
    this.aimOscCount = 0;
    this.stationaryTicks = 0;
    this.dodging = false;
    this.smoothDodgeX = 0.0;
    this.smoothDodgeY = 0.0;
    this.dodgeDirMove = 1;
    this.dodgeCommitTicks = 0;
    this.inAimLock = false;
    this.scootTicks = 0;
    this.scootDx = 0.0;
    this.scootDy = 0.0;
    this.scootMove = 1;
    this.committedMove = 1;
    this.moveHoldTicks = 0;
  }

  private updateEnemyVelocity(world: PhysicsWorld, tankId: number): [number, number] {
    const enemy = world.tanks.length >= 2 ? world.tanks[1 - tankId] : null;
    if (enemy === null || !enemy.alive) {
      this.prevEnemyPos = null;
      this.enemyVel = [0.0, 0.0];
      return [0.0, 0.0];
    }

    if (this.prevEnemyPos === null) {
      this.prevEnemyPos = [enemy.x, enemy.y];
      this.enemyVel = [0.0, 0.0];
      return [0.0, 0.0];
    }

    let rawVx = (enemy.x - this.prevEnemyPos[0]) / Math.max(1e-6, world.dt);
    let rawVy = (enemy.y - this.prevEnemyPos[1]) / Math.max(1e-6, world.dt);
    const spd = Math.hypot(rawVx, rawVy);
    const maxSpd = world.forwardSpeed * 1.15;
    if (spd > maxSpd) {
      rawVx = (rawVx / spd) * maxSpd;
      rawVy = (rawVy / spd) * maxSpd;
    }

    const evx = 0.6 * this.enemyVel[0] + 0.4 * rawVx;
    const evy = 0.6 * this.enemyVel[1] + 0.4 * rawVy;
    this.prevEnemyPos = [enemy.x, enemy.y];
    this.enemyVel = [evx, evy];
    return [evx, evy];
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
      if (Math.abs(diffBwd) + 0.22 < Math.abs(diffFwd)) {
        const turnAct = diffBwd > 0.10 ? 2 : diffBwd < -0.10 ? 0 : 1;
        return [0, turnAct];
      }
    }
    const turnAct = diffFwd > 0.09 ? 2 : diffFwd < -0.09 ? 0 : 1;
    const moveAct = Math.abs(diffFwd) < 1.15 ? 2 : 1;
    return [moveAct, turnAct];
  }

  private steerWithFixedMove(
    tankAngle: number,
    vx: number,
    vy: number,
    fixedMove: number,
  ): number {
    const desiredAngle = Math.atan2(vy, vx);
    if (fixedMove === 0) {
      const diffBwd = wrapAngle(desiredAngle - (tankAngle + Math.PI));
      return diffBwd > 0.10 ? 2 : diffBwd < -0.10 ? 0 : 1;
    }
    const diffFwd = wrapAngle(desiredAngle - tankAngle);
    return diffFwd > 0.09 ? 2 : diffFwd < -0.09 ? 0 : 1;
  }

  private applyMoveSmooth(moveAct: number, emergency: boolean = false): number {
    if (
      !emergency &&
      this.moveHoldTicks > 0 &&
      (this.committedMove === 0 || this.committedMove === 2) &&
      (moveAct === 0 || moveAct === 2) &&
      moveAct !== this.committedMove
    ) {
      this.moveHoldTicks -= 1;
      return this.committedMove;
    }
    if ((moveAct === 0 || moveAct === 2) && moveAct !== this.committedMove) {
      this.committedMove = moveAct;
      this.moveHoldTicks = 3;
    } else if (this.moveHoldTicks > 0) {
      this.moveHoldTicks -= 1;
    }
    return moveAct;
  }

  private pickScootDirection(
    world: PhysicsWorld,
    tankId: number,
    enemyTank: { x: number; y: number },
  ): [number, number] {
    const selfTank = world.tanks[tankId];
    const dxRaw = selfTank.x - enemyTank.x;
    const dyRaw = selfTank.y - enemyTank.y;
    const dist = Math.hypot(dxRaw, dyRaw);
    const ax = dist > 1e-6 ? dxRaw / dist : -Math.cos(selfTank.angle);
    const ay = dist > 1e-6 ? dyRaw / dist : -Math.sin(selfTank.angle);

    const candidates: Array<[number, number, number]> = [
      [ax, ay, dist < 150.0 ? 20.0 : 0.0],
      [-ay, ax, dist >= 150.0 ? 15.0 : 0.0],
      [ay, -ax, dist >= 150.0 ? 15.0 : 0.0],
    ];
    let bestScore = -1e18;
    let bestVec: [number, number] = [ax, ay];
    for (const [cx, cy, pref] of candidates) {
      const hw = rayNearestWall(
        selfTank.x,
        selfTank.y,
        cx,
        cy,
        90.0,
        world.maze.segments,
        -1,
        world.eps,
      );
      const clearance = hw.hit ? hw.t : 90.0;
      const score = clearance + pref;
      if (score > bestScore) {
        bestScore = score;
        bestVec = [cx, cy];
      }
    }
    return bestVec;
  }

  private checkSafeFire(
    world: PhysicsWorld,
    tankId: number,
    evx: number,
    evy: number,
  ): number {
    const selfTank = world.tanks[tankId];
    const enemyTank = world.tanks.length >= 2 ? world.tanks[1 - tankId] : null;
    if (enemyTank === null || !enemyTank.alive) return 0;
    if (selfTank.activeBullets >= world.maxBullets || selfTank.fireCooldownTimer > 1e-9) {
      return 0;
    }

    const r0 = world.castBounceRayFromTank(tankId, 0.0);
    let leadHit = false;
    if (r0.hitEnemy === 0 && Math.hypot(evx, evy) > 20.0) {
      const scan = world.scanLaikaAimFromTank(tankId, evx, evy, 620.0);
      if (scan.found === 1 && scan.bounces === 0 && Math.abs(scan.relRad) <= 0.065) {
        leadHit = true;
      }
    }

    if (
      !((r0.hitEnemy === 1 && r0.hitSelf === 0 && r0.numBounces <= 2 && r0.totalDist < 620.0) || leadHit)
    ) {
      return 0;
    }

    const guardRad = (4.0 * Math.PI) / 180.0;
    const rl = world.castBounceRayFromTank(tankId, -guardRad);
    const rr = world.castBounceRayFromTank(tankId, guardRad);
    if (rl.hitSelf !== 0 || rr.hitSelf !== 0) return 0;

    if (r0.numBounces >= 1 && !leadHit) {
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
      if (fw.hit && fw.t < world.tankRadius + 11.0) return 0;
    }

    return 1;
  }

  act(world: PhysicsWorld, tankId: number): [number, number, number] {
    const selfTank = world.tanks[tankId];
    if (!selfTank.alive) return [1, 1, 0];

    const enemyTank = world.tanks.length >= 2 ? world.tanks[1 - tankId] : null;
    const [evx, evy] = this.updateEnemyVelocity(world, tankId);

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
        this.inAimLock = false;
        this.dodging = false;
        this.smoothDodgeX = 0.0;
        this.smoothDodgeY = 0.0;
        this.dodgeDirMove = 1;
        this.dodgeCommitTicks = 0;
        this.scootTicks = 0;
        this.scootMove = 1;
        this.committedMove = 0;
        this.moveHoldTicks = 4;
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
        this.inAimLock = false;
        this.dodging = false;
        this.smoothDodgeX = 0.0;
        this.smoothDodgeY = 0.0;
        this.dodgeDirMove = 1;
        this.dodgeCommitTicks = 0;
        this.scootTicks = 0;
        this.scootMove = 1;
        this.committedMove = 0;
        this.moveHoldTicks = 4;
        this.lastMove = 0;
        return [0, this.unstuckTurn, 0];
      }
    }

    // 1. Safe Fire check & LOS-gated close-range Shoot-and-Scoot trigger
    const enemyDist =
      enemyTank !== null && enemyTank.alive
        ? Math.hypot(enemyTank.x - selfTank.x, enemyTank.y - selfTank.y)
        : 1e9;
    let hasLos = false;
    if (enemyTank !== null && enemyTank.alive && enemyDist > 1e-6) {
      const losHit = rayNearestWall(
        selfTank.x,
        selfTank.y,
        (enemyTank.x - selfTank.x) / enemyDist,
        (enemyTank.y - selfTank.y) / enemyDist,
        enemyDist,
        world.maze.segments,
        -1,
        world.eps,
      );
      hasLos = !(losHit.hit && losHit.t < enemyDist - 2.0);
    }

    const fireAct = this.checkSafeFire(world, tankId, evx, evy);
    if (fireAct === 1) {
      this.aimStallTicks = 0;
      this.aimOscCount = 0;
      this.lastAimTurn = 1;
      this.stationaryTicks = 0;
      this.inAimLock = false;
      if (enemyTank !== null && enemyTank.alive && enemyDist < 180.0 && hasLos) {
        const [sdx, sdy] = this.pickScootDirection(world, tankId, enemyTank);
        this.scootDx = sdx;
        this.scootDy = sdy;
        this.scootTicks = 5;
        const [scMove] = this.steerTowardWorldVec(selfTank.angle, sdx, sdy, true);
        this.scootMove = scMove;
      }
    }

    // 2. 1-2 Bounce Predictive Dodge with hysteresis, EMA smoothing, and 5-tick move commit
    const dodge = world.computePredictiveDodgeFromTank(tankId);
    if (!this.dodging && dodge.urgency > 0.34) {
      this.dodging = true;
    } else if (this.dodging && dodge.urgency < 0.16) {
      this.dodging = false;
    }

    if (this.dodging) {
      this.aimStallTicks = 0;
      this.aimOscCount = 0;
      this.lastAimTurn = 1;
      this.inAimLock = false;
      this.scootTicks = 0;
      if (dodge.urgency > 1e-6) {
        if (Math.hypot(this.smoothDodgeX, this.smoothDodgeY) <= 1e-6) {
          this.smoothDodgeX = dodge.ux;
          this.smoothDodgeY = dodge.uy;
        } else {
          const sx = 0.55 * this.smoothDodgeX + 0.45 * dodge.ux;
          const sy = 0.55 * this.smoothDodgeY + 0.45 * dodge.uy;
          const sm = Math.hypot(sx, sy);
          if (sm > 1e-6) {
            this.smoothDodgeX = sx / sm;
            this.smoothDodgeY = sy / sm;
          }
        }
      }

      let [moveAct, turnAct] = this.steerTowardWorldVec(
        selfTank.angle,
        this.smoothDodgeX,
        this.smoothDodgeY,
        true,
      );
      if (
        this.dodgeCommitTicks > 0 &&
        (this.dodgeDirMove === 0 || this.dodgeDirMove === 2) &&
        moveAct !== this.dodgeDirMove &&
        dodge.urgency < 0.85
      ) {
        moveAct = this.dodgeDirMove;
        turnAct = this.steerWithFixedMove(
          selfTank.angle,
          this.smoothDodgeX,
          this.smoothDodgeY,
          moveAct,
        );
        this.dodgeCommitTicks -= 1;
      } else {
        if ((moveAct === 0 || moveAct === 2) && moveAct !== this.dodgeDirMove) {
          this.dodgeDirMove = moveAct;
          this.dodgeCommitTicks = 5;
        } else if (this.dodgeCommitTicks > 0) {
          this.dodgeCommitTicks -= 1;
        }
      }

      this.committedMove = moveAct;
      this.moveHoldTicks = 0;
      this.lastMove = moveAct;
      return [moveAct, turnAct, fireAct];
    }

    this.smoothDodgeX = 0.0;
    this.smoothDodgeY = 0.0;
    this.dodgeCommitTicks = 0;
    this.dodgeDirMove = 1;

    // 2.5 Shoot-and-Scoot: step smoothly into cover after firing (exit as soon as ready to fire again)
    if (this.scootTicks > 0) {
      if (fireAct === 0 && selfTank.fireCooldownTimer <= 1e-9) {
        this.scootTicks = 0;
      } else {
        this.scootTicks -= 1;
        let moveAct: number;
        let turnAct: number;
        if (this.scootMove === 0 || this.scootMove === 2) {
          moveAct = this.scootMove;
          turnAct = this.steerWithFixedMove(selfTank.angle, this.scootDx, this.scootDy, moveAct);
        } else {
          [moveAct, turnAct] = this.steerTowardWorldVec(
            selfTank.angle,
            this.scootDx,
            this.scootDy,
            true,
          );
        }
        moveAct = this.applyMoveSmooth(moveAct, false);
        this.lastMove = moveAct;
        return [moveAct, turnAct, fireAct];
      }
    }

    // 3. Long-Range Lead + Ricochet Aim Lock (620px, up to 2 bounces)
    const canFire =
      selfTank.activeBullets < world.maxBullets && selfTank.fireCooldownTimer <= 1e-9;
    if (this.aimCooldownTicks > 0) {
      this.aimCooldownTicks--;
    } else if (canFire && enemyTank !== null && enemyTank.alive) {
      const scan = world.scanLaikaAimFromTank(tankId, evx, evy, 620.0);
      if (scan.found === 1) {
        const turnAct = scan.relRad > 0.06 ? 2 : scan.relRad < -0.06 ? 0 : 1;
        if (turnAct === 1 && fireAct === 0) {
          this.aimCooldownTicks = 10;
        } else {
          if (
            fireAct === 0 &&
            turnAct !== 1 &&
            this.lastAimTurn !== 1 &&
            turnAct === 2 - this.lastAimTurn
          ) {
            this.aimOscCount += Math.abs(scan.relRad) > 0.35 ? 2 : 1;
          }
          if (turnAct !== 1) {
            this.lastAimTurn = turnAct;
          }

          let moveAct = 1;
          if (Math.abs(scan.relRad) < 0.14 || enemyDist <= 260.0) {
            moveAct = 1;
          } else if (Math.abs(scan.relRad) < 1.00 && enemyDist > 260.0) {
            const [bfsDx, bfsDy] = world.maze.getBfsDirection(
              selfTank.x,
              selfTank.y,
              enemyTank.x,
              enemyTank.y,
            );
            const fwdDot = bfsDx * Math.cos(selfTank.angle) + bfsDy * Math.sin(selfTank.angle);
            moveAct = fwdDot > 0.30 ? 2 : 1;
          }

          if (moveAct === 1 && fireAct === 0) {
            this.aimStallTicks += 1;
          } else {
            this.aimStallTicks = 0;
          }

          if (this.aimOscCount >= 2 || this.aimStallTicks >= 14) {
            this.aimCooldownTicks = 16;
          } else {
            this.inAimLock = true;
            moveAct = this.applyMoveSmooth(moveAct, false);
            this.lastMove = moveAct;
            return [moveAct, turnAct, fireAct];
          }
        }
      }
    }

    if (this.inAimLock && fireAct === 0 && this.aimCooldownTicks === 0) {
      this.aimCooldownTicks = 4;
    }
    this.inAimLock = false;
    this.aimStallTicks = 0;
    this.aimOscCount = 0;
    this.lastAimTurn = 1;

    // 4. LOS-Gated Tactical Spacing (< 150px) + Smooth BFS Pursuit
    if (enemyTank !== null && enemyTank.alive) {
      if (enemyDist < 150.0 && hasLos) {
        const [navDx, navDy] = this.pickScootDirection(world, tankId, enemyTank);
        let [moveAct, turnAct] = this.steerTowardWorldVec(
          selfTank.angle,
          navDx,
          navDy,
          true,
        );
        moveAct = this.applyMoveSmooth(moveAct, false);
        this.lastMove = moveAct;
        return [moveAct, turnAct, fireAct];
      }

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
        let [moveAct, turnAct] = this.steerTowardWorldVec(
          selfTank.angle,
          navDx,
          navDy,
          false,
        );
        moveAct = this.applyMoveSmooth(moveAct, false);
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
