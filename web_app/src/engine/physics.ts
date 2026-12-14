import { GAME_CONFIG, type GameConfig } from './config';
import { Maze, type WallSegment } from './maze';

export const TWO_PI = 2.0 * Math.PI;

export const WIDE_SCAN_ANGLES_RAD: readonly number[] = [
  0, -6, 6, -12, 12, -18, 18, -26, 26, -36, 36, -48, 48, -65, 65, -90, 90,
].map((deg) => (deg * Math.PI) / 180.0);

export const LAIKA_SCAN_ANGLES_RAD: readonly number[] = [
  0, -3, 3, -6, 6, -10, 10, -15, 15, -20, 20, -28, 28, -38, 38, -50, 50,
  -65, 65, -80, 80, -100, 100, -125, 125, -150, 150, 180,
].map((deg) => (deg * Math.PI) / 180.0);

export function wrapAngle(angle: number): number {
  const m = ((angle + Math.PI) % TWO_PI + TWO_PI) % TWO_PI;
  return m - Math.PI;
}

export function resolveCircleWalls(
  x: number,
  y: number,
  radius: number,
  walls: readonly WallSegment[],
  iterations: number = 4,
  eps: number = 1e-6,
): [number, number] {
  const nWalls = walls.length;
  const rSq = radius * radius;
  const epsSq = eps * eps;
  let cxOut = x;
  let cyOut = y;

  for (let iter = 0; iter < iterations; iter++) {
    for (let i = 0; i < nWalls; i++) {
      const [x1, y1, x2, y2] = walls[i];
      const wx = x2 - x1;
      const wy = y2 - y1;
      const segLenSq = wx * wx + wy * wy;
      if (segLenSq <= epsSq) continue;

      let u = ((cxOut - x1) * wx + (cyOut - y1) * wy) / segLenSq;
      if (u < 0.0) u = 0.0;
      else if (u > 1.0) u = 1.0;

      const cx = x1 + u * wx;
      const cy = y1 + u * wy;
      const dx = cxOut - cx;
      const dy = cyOut - cy;
      const distSq = dx * dx + dy * dy;

      if (distSq < rSq) {
        if (distSq > epsSq) {
          const dist = Math.sqrt(distSq);
          const push = radius - dist;
          cxOut += (dx / dist) * push;
          cyOut += (dy / dist) * push;
        } else {
          const segLen = Math.sqrt(segLenSq);
          const nx = -wy / segLen;
          const ny = wx / segLen;
          cxOut += nx * radius;
          cyOut += ny * radius;
        }
      }
    }
  }

  return [cxOut, cyOut];
}

export interface RayHit {
  hit: boolean;
  t: number;
  nx: number;
  ny: number;
  idx: number;
}

export function rayNearestWall(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  maxDist: number,
  walls: readonly WallSegment[],
  ignoreWallIdx: number = -1,
  eps: number = 1e-6,
): RayHit {
  const nWalls = walls.length;
  let bestT = maxDist + 1.0;
  let bestNx = 0.0;
  let bestNy = 0.0;
  let bestIdx = -1;
  let hit = false;
  const uTol = 1e-9;

  for (let i = 0; i < nWalls; i++) {
    const [x1, y1, x2, y2] = walls[i];
    const sx = x2 - x1;
    const sy = y2 - y1;
    const denom = dx * sy - dy * sx;
    if (Math.abs(denom) <= 1e-12) continue;

    const rx = x1 - ox;
    const ry = y1 - oy;
    let t = (rx * sy - ry * sx) / denom;
    if (t < -1e-9 || t > maxDist) continue;

    const u = (rx * dy - ry * dx) / denom;
    if (u < -uTol || u > 1.0 + uTol) continue;

    if (t < 0.0) t = 0.0;
    if (i === ignoreWallIdx && t < eps) continue;

    if (t < bestT) {
      const segLen = Math.hypot(sx, sy);
      if (segLen <= 1e-12) continue;
      let nx = -sy / segLen;
      let ny = sx / segLen;
      if (nx * dx + ny * dy > 0.0) {
        nx = -nx;
        ny = -ny;
      }
      hit = true;
      bestT = t;
      bestNx = nx;
      bestNy = ny;
      bestIdx = i;
    }
  }

  if (!hit) {
    return { hit: false, t: maxDist, nx: 0.0, ny: 0.0, idx: -1 };
  }
  return { hit: true, t: bestT, nx: bestNx, ny: bestNy, idx: bestIdx };
}

export function segmentCircleHit(
  x0: number,
  y0: number,
  dx: number,
  dy: number,
  segLen: number,
  cx: number,
  cy: number,
  radius: number,
): { hit: boolean; tEnter: number; tExit: number } {
  if (segLen < 0.0) return { hit: false, tEnter: 0.0, tExit: 0.0 };

  const fx = x0 - cx;
  const fy = y0 - cy;
  const b = fx * dx + fy * dy;
  const c = fx * fx + fy * fy - radius * radius;
  const disc = b * b - c;
  if (disc < 0.0) return { hit: false, tEnter: 0.0, tExit: 0.0 };

  const sqrtDisc = Math.sqrt(disc);
  const t1 = -b - sqrtDisc;
  const t2 = -b + sqrtDisc;
  if (t2 < 0.0 || t1 > segLen) return { hit: false, tEnter: 0.0, tExit: 0.0 };

  const tEnter = t1 > 0.0 ? t1 : 0.0;
  const tExit = t2 < segLen ? t2 : segLen;
  if (tExit < tEnter) return { hit: false, tEnter: 0.0, tExit: 0.0 };
  return { hit: true, tEnter, tExit };
}

export function sweepSpawnMuzzle(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  barrelLength: number,
  walls: readonly WallSegment[],
  maxBounces: number = 8,
  eps: number = 1e-6,
  bouncePushEps: number = 1e-4,
): { x: number; y: number; dx: number; dy: number; ignoreIdx: number } {
  let px = ox;
  let py = oy;
  let rdx = dx;
  let rdy = dy;
  let remaining = barrelLength;
  let ignoreIdx = -1;

  for (let b = 0; b < maxBounces; b++) {
    if (remaining <= eps) break;
    const res = rayNearestWall(px, py, rdx, rdy, remaining, walls, ignoreIdx, eps);
    if (!res.hit) {
      px += rdx * remaining;
      py += rdy * remaining;
      remaining = 0.0;
      break;
    }

    if (res.t > bouncePushEps) {
      const moveDist = res.t - bouncePushEps;
      px += rdx * moveDist;
      py += rdy * moveDist;
      remaining -= res.t;
    } else {
      px += rdx * res.t + res.nx * bouncePushEps;
      py += rdy * res.t + res.ny * bouncePushEps;
      remaining -= res.t;
    }

    const dot = rdx * res.nx + rdy * res.ny;
    rdx = rdx - 2.0 * dot * res.nx;
    rdy = rdy - 2.0 * dot * res.ny;
    const norm = Math.hypot(rdx, rdy);
    if (norm > 1e-12) {
      rdx /= norm;
      rdy /= norm;
    }
    ignoreIdx = res.idx;
  }

  return { x: px, y: py, dx: rdx, dy: rdy, ignoreIdx };
}

export function advanceBulletStep(
  bx: number,
  by: number,
  vx: number,
  vy: number,
  age: number,
  ownerId: number,
  dt: number,
  walls: readonly WallSegment[],
  tankXs: readonly number[],
  tankYs: readonly number[],
  tankAlives: readonly boolean[],
  hitRadius: number,
  selfImmunityTime: number,
  maxBouncesPerStep: number = 12,
  eps: number = 1e-6,
  bouncePushEps: number = 1e-4,
): {
  hitTankId: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  age: number;
  bounces: number;
} {
  const speed = Math.hypot(vx, vy);
  if (speed <= eps || dt <= 0.0) {
    return { hitTankId: -1, x: bx, y: by, vx, vy, age: age + dt, bounces: 0 };
  }

  let dx = vx / speed;
  let dy = vy / speed;
  let px = bx;
  let py = by;
  let remainingDist = speed * dt;
  let timeCursor = age;
  let bounces = 0;
  let ignoreWallIdx = -1;
  const nTanks = tankXs.length;

  for (let iter = 0; iter < maxBouncesPerStep + 1; iter++) {
    if (remainingDist <= 1e-9) break;

    const wallRes = rayNearestWall(px, py, dx, dy, remainingDist, walls, ignoreWallIdx, eps);
    const substepLen = wallRes.hit ? wallRes.t : remainingDist;

    let bestTankId = -1;
    let bestTankT = substepLen + 1.0;

    for (let tid = 0; tid < nTanks; tid++) {
      if (!tankAlives[tid]) continue;
      const cRes = segmentCircleHit(px, py, dx, dy, substepLen, tankXs[tid], tankYs[tid], hitRadius);
      if (!cRes.hit) continue;

      let effectiveT: number;
      if (tid === ownerId) {
        const timeAtExit = timeCursor + cRes.tExit / speed;
        if (timeAtExit < selfImmunityTime) continue;
        let minDistImmunity = (selfImmunityTime - timeCursor) * speed;
        if (minDistImmunity < 0.0) minDistImmunity = 0.0;
        effectiveT = cRes.tEnter >= minDistImmunity ? cRes.tEnter : minDistImmunity;
        if (effectiveT > cRes.tExit + 1e-9) continue;
      } else {
        effectiveT = cRes.tEnter;
      }

      if (effectiveT < bestTankT) {
        bestTankT = effectiveT;
        bestTankId = tid;
      }
    }

    if (bestTankId >= 0) {
      px += dx * bestTankT;
      py += dy * bestTankT;
      const newAge = timeCursor + bestTankT / speed;
      return { hitTankId: bestTankId, x: px, y: py, vx: dx * speed, vy: dy * speed, age: newAge, bounces };
    }

    if (!wallRes.hit) {
      px += dx * remainingDist;
      py += dy * remainingDist;
      timeCursor += remainingDist / speed;
      remainingDist = 0.0;
      break;
    }

    if (wallRes.t > bouncePushEps) {
      const moveDist = wallRes.t - bouncePushEps;
      px += dx * moveDist;
      py += dy * moveDist;
      timeCursor += moveDist / speed;
      remainingDist -= moveDist;
    } else {
      px += dx * wallRes.t + wallRes.nx * bouncePushEps;
      py += dy * wallRes.t + wallRes.ny * bouncePushEps;
      timeCursor += wallRes.t / speed;
      remainingDist -= wallRes.t;
      if (remainingDist < 0.0) remainingDist = 0.0;
    }

    const dot = dx * wallRes.nx + dy * wallRes.ny;
    dx = dx - 2.0 * dot * wallRes.nx;
    dy = dy - 2.0 * dot * wallRes.ny;
    const norm = Math.hypot(dx, dy);
    if (norm > 1e-12) {
      dx /= norm;
      dy /= norm;
    }

    bounces++;
    ignoreWallIdx = wallRes.idx;
    if (bounces >= maxBouncesPerStep) break;
  }

  return { hitTankId: -1, x: px, y: py, vx: dx * speed, vy: dy * speed, age: age + dt, bounces };
}

export function castWallRays(
  ox: number,
  oy: number,
  baseAngle: number,
  numRays: number,
  maxDist: number,
  walls: readonly WallSegment[],
  eps: number = 1e-6,
): number[] {
  const dists = new Array<number>(numRays);
  const stepAngle = TWO_PI / numRays;
  for (let i = 0; i < numRays; i++) {
    const ang = baseAngle + i * stepAngle;
    const dx = Math.cos(ang);
    const dy = Math.sin(ang);
    const res = rayNearestWall(ox, oy, dx, dy, maxDist, walls, -1, eps);
    dists[i] = res.hit ? res.t : maxDist;
  }
  return dists;
}

export interface BounceRayResult {
  hitEnemy: number;
  hitSelf: number;
  totalDist: number;
  numBounces: number;
}

export interface BounceRayTrace extends BounceRayResult {
  points: Array<{ x: number; y: number }>;
}

export function traceBounceRay(
  ox: number,
  oy: number,
  angle: number,
  walls: readonly WallSegment[],
  selfX: number,
  selfY: number,
  enemyX: number,
  enemyY: number,
  enemyAlive: boolean,
  hitRadius: number,
  maxBounces: number = 3,
  maxDist: number = 1000.0,
  minSelfHitDist: number = 0.0,
  eps: number = 1e-6,
  bouncePushEps: number = 1e-4,
): BounceRayTrace {
  let px = ox;
  let py = oy;
  let dx = Math.cos(angle);
  let dy = Math.sin(angle);
  let totalDist = 0.0;
  let bounces = 0;
  let ignoreWallIdx = -1;
  const points: Array<{ x: number; y: number }> = [{ x: px, y: py }];

  while (totalDist < maxDist - 1e-9) {
    const remaining = maxDist - totalDist;
    const wallRes = rayNearestWall(px, py, dx, dy, remaining, walls, ignoreWallIdx, eps);
    const segLen = wallRes.hit ? wallRes.t : remaining;

    let enemyT = segLen + 1.0;
    let enemyHit = false;
    if (enemyAlive) {
      const eRes = segmentCircleHit(px, py, dx, dy, segLen, enemyX, enemyY, hitRadius);
      if (eRes.hit) {
        enemyHit = true;
        enemyT = eRes.tEnter;
      }
    }

    let selfT = segLen + 1.0;
    let selfHit = false;
    if (bounces >= 1) {
      const sRes = segmentCircleHit(px, py, dx, dy, segLen, selfX, selfY, hitRadius);
      if (sRes.hit && totalDist + sRes.tExit >= minSelfHitDist) {
        const needDist = minSelfHitDist - totalDist;
        const effS = sRes.tEnter >= needDist ? sRes.tEnter : needDist;
        if (effS <= sRes.tExit + 1e-9) {
          selfHit = true;
          selfT = effS;
        }
      }
    }

    if (enemyHit && (!selfHit || enemyT <= selfT)) {
      points.push({ x: px + dx * enemyT, y: py + dy * enemyT });
      return { hitEnemy: 1, hitSelf: 0, totalDist: totalDist + enemyT, numBounces: bounces, points };
    }
    if (selfHit) {
      points.push({ x: px + dx * selfT, y: py + dy * selfT });
      return { hitEnemy: 0, hitSelf: 1, totalDist: totalDist + selfT, numBounces: bounces, points };
    }

    if (!wallRes.hit || bounces >= maxBounces) {
      points.push({ x: px + dx * segLen, y: py + dy * segLen });
      totalDist += segLen;
      break;
    }

    if (wallRes.t > bouncePushEps) {
      const moveDist = wallRes.t - bouncePushEps;
      px += dx * moveDist;
      py += dy * moveDist;
      totalDist += moveDist;
    } else {
      px += dx * wallRes.t + wallRes.nx * bouncePushEps;
      py += dy * wallRes.t + wallRes.ny * bouncePushEps;
      totalDist += wallRes.t;
    }
    points.push({ x: px, y: py });

    const dot = dx * wallRes.nx + dy * wallRes.ny;
    dx = dx - 2.0 * dot * wallRes.nx;
    dy = dy - 2.0 * dot * wallRes.ny;
    const norm = Math.hypot(dx, dy);
    if (norm > 1e-12) {
      dx /= norm;
      dy /= norm;
    }

    bounces++;
    ignoreWallIdx = wallRes.idx;
  }

  return { hitEnemy: 0, hitSelf: 0, totalDist, numBounces: bounces, points };
}

export function castBounceRay(
  ox: number,
  oy: number,
  angle: number,
  walls: readonly WallSegment[],
  selfX: number,
  selfY: number,
  enemyX: number,
  enemyY: number,
  enemyAlive: boolean,
  hitRadius: number,
  maxBounces: number = 3,
  maxDist: number = 1000.0,
  minSelfHitDist: number = 0.0,
  eps: number = 1e-6,
  bouncePushEps: number = 1e-4,
): BounceRayResult {
  const res = traceBounceRay(
    ox,
    oy,
    angle,
    walls,
    selfX,
    selfY,
    enemyX,
    enemyY,
    enemyAlive,
    hitRadius,
    maxBounces,
    maxDist,
    minSelfHitDist,
    eps,
    bouncePushEps,
  );
  return {
    hitEnemy: res.hitEnemy,
    hitSelf: res.hitSelf,
    totalDist: res.totalDist,
    numBounces: res.numBounces,
  };
}

export interface WideBounceScanResult {
  found: number;
  relRad: number;
  dist: number;
  bounces: number;
}

export function scanBestBounceShot(
  selfX: number,
  selfY: number,
  selfAngle: number,
  enemyX: number,
  enemyY: number,
  enemyAlive: boolean,
  barrelLength: number,
  hitRadius: number,
  minSelfDist: number,
  maxBounces: number,
  maxDist: number,
  maxShotDist: number,
  scanAnglesRad: readonly number[],
  walls: readonly WallSegment[],
  eps: number = 1e-6,
  bouncePushEps: number = 1e-4,
): WideBounceScanResult {
  if (!enemyAlive) {
    return { found: 0, relRad: 0.0, dist: maxDist, bounces: maxBounces };
  }

  const directRel = wrapAngle(Math.atan2(enemyY - selfY, enemyX - selfX) - selfAngle);
  const nScan = scanAnglesRad.length;

  let found = 0;
  let bestBounces = 999;
  let bestDist = 1e18;
  let bestAbsRel = 1e18;
  let bestRel = 0.0;

  for (let idx = 0; idx < nScan + 1; idx++) {
    const relRad = idx < nScan ? scanAnglesRad[idx] : directRel;
    const rayAngle = selfAngle + relRad;
    const dx = Math.cos(rayAngle);
    const dy = Math.sin(rayAngle);

    const muzzle = sweepSpawnMuzzle(
      selfX,
      selfY,
      dx,
      dy,
      barrelLength,
      walls,
      8,
      eps,
      bouncePushEps,
    );
    const effectiveAngle = Math.atan2(muzzle.dy, muzzle.dx);
    const res = castBounceRay(
      muzzle.x,
      muzzle.y,
      effectiveAngle,
      walls,
      selfX,
      selfY,
      enemyX,
      enemyY,
      enemyAlive,
      hitRadius,
      maxBounces,
      maxDist,
      minSelfDist,
      eps,
      bouncePushEps,
    );

    if (res.hitEnemy === 1 && res.hitSelf === 0 && res.numBounces <= 2 && res.totalDist < maxShotDist) {
      const absRel = Math.abs(relRad);
      let isBetter = false;
      if (res.numBounces < bestBounces) {
        isBetter = true;
      } else if (res.numBounces === bestBounces) {
        if (res.totalDist < bestDist) {
          isBetter = true;
        } else if (res.totalDist === bestDist && absRel < bestAbsRel) {
          isBetter = true;
        }
      }
      if (isBetter) {
        found = 1;
        bestBounces = res.numBounces;
        bestDist = res.totalDist;
        bestAbsRel = absRel;
        bestRel = relRad;
      }
    }
  }

  if (found === 0) {
    return { found: 0, relRad: 0.0, dist: maxDist, bounces: maxBounces };
  }
  return { found: 1, relRad: bestRel, dist: bestDist, bounces: bestBounces };
}

export interface PredictiveDodgeResult {
  urgency: number;
  ux: number;
  uy: number;
}

export function computePredictiveDodgeVector(
  selfX: number,
  selfY: number,
  tankRadius: number,
  hitRadius: number,
  selfImmunityTime: number,
  selfTankId: number,
  bullets: readonly BulletState[],
  walls: readonly WallSegment[],
  eps: number = 1e-6,
  bouncePushEps: number = 1e-4,
): PredictiveDodgeResult {
  const horizon = 0.90;
  const dangerRadius = hitRadius + 18.0;
  let dodgeX = 0.0;
  let dodgeY = 0.0;
  let totalThreat = 0.0;

  for (let i = 0; i < bullets.length; i++) {
    const b = bullets[i];
    const speed = Math.hypot(b.vx, b.vy);
    if (speed <= eps) continue;

    let px = b.x;
    let py = b.y;
    let dx = b.vx / speed;
    let dy = b.vy / speed;
    let remDist = speed * horizon;
    let timeCursor = 0.0;
    let curAge = b.age;
    let simBounces = b.bounces;
    const owner = b.ownerId;
    let ignoreIdx = -1;

    for (let segStep = 0; segStep < 3; segStep++) {
      if (remDist <= 1e-6) break;
      const wallRes = rayNearestWall(px, py, dx, dy, remDist, walls, ignoreIdx, eps);
      const segLen = wallRes.hit ? wallRes.t : remDist;

      const rx = px - selfX;
      const ry = py - selfY;
      const sProj = -(rx * dx + ry * dy);
      let sCpa = sProj;
      if (sCpa < 0.0) sCpa = 0.0;
      else if (sCpa > segLen) sCpa = segLen;

      const immuneSeg =
        owner === selfTankId &&
        simBounces === 0 &&
        curAge + sCpa / speed < selfImmunityTime;

      if (!immuneSeg) {
        const cx = rx + dx * sCpa;
        const cy = ry + dy * sCpa;
        const cpaDist = Math.hypot(cx, cy);
        const timeToCpa = timeCursor + sCpa / speed;

        if (cpaDist < dangerRadius) {
          let ex: number;
          let ey: number;
          if (cpaDist > 1e-3) {
            ex = -cx / cpaDist;
            ey = -cy / cpaDist;
          } else {
            const h1 = rayNearestWall(selfX, selfY, -dy, dx, tankRadius + 35.0, walls, -1, eps);
            const h2 = rayNearestWall(selfX, selfY, dy, -dx, tankRadius + 35.0, walls, -1, eps);
            const c1 = h1.hit ? h1.t : tankRadius + 35.0;
            const c2 = h2.hit ? h2.t : tankRadius + 35.0;
            if (c1 >= c2) {
              ex = -dy;
              ey = dx;
            } else {
              ex = dy;
              ey = -dx;
            }
          }
          const bounceScale = segStep === 0 ? 1.0 : 0.85;
          const w = bounceScale / ((timeToCpa + 0.06) * (cpaDist + 3.0));
          dodgeX += ex * w;
          dodgeY += ey * w;
          totalThreat += w;
          break;
        }
      }

      if (!wallRes.hit) break;

      if (wallRes.t > bouncePushEps) {
        const moveDist = wallRes.t - bouncePushEps;
        px += dx * moveDist;
        py += dy * moveDist;
        timeCursor += moveDist / speed;
        curAge += moveDist / speed;
        remDist -= moveDist;
      } else {
        px += dx * wallRes.t + wallRes.nx * bouncePushEps;
        py += dy * wallRes.t + wallRes.ny * bouncePushEps;
        timeCursor += wallRes.t / speed;
        curAge += wallRes.t / speed;
        remDist -= wallRes.t;
      }

      const dot = dx * wallRes.nx + dy * wallRes.ny;
      dx = dx - 2.0 * dot * wallRes.nx;
      dy = dy - 2.0 * dot * wallRes.ny;
      const norm = Math.hypot(dx, dy);
      if (norm > 1e-12) {
        dx /= norm;
        dy /= norm;
      }
      simBounces++;
      ignoreIdx = wallRes.idx;
    }
  }

  if (totalThreat > 0.0) {
    for (let k = 0; k < 8; k++) {
      const ang = (k * TWO_PI) / 8.0;
      const wx = Math.cos(ang);
      const wy = Math.sin(ang);
      const hw = rayNearestWall(selfX, selfY, wx, wy, tankRadius + 12.0, walls, -1, eps);
      if (hw.hit && hw.t < tankRadius + 12.0) {
        const gap = Math.max(1.0, hw.t - tankRadius + 2.0);
        const wPush = 0.025 / gap;
        dodgeX -= wx * wPush;
        dodgeY -= wy * wPush;
      }
    }
  }

  const mag = Math.hypot(dodgeX, dodgeY);
  if (mag <= 1e-9 || totalThreat <= 0.0) {
    return { urgency: 0.0, ux: 0.0, uy: 0.0 };
  }
  const urgency = Math.min(1.0, totalThreat * 8.0);
  return { urgency, ux: dodgeX / mag, uy: dodgeY / mag };
}

export interface BulletBounceThreatResult {
  threat: number;
  timeNorm: number;
}

export function computeBulletBounceThreat(
  bx: number,
  by: number,
  bvx: number,
  bvy: number,
  bAge: number,
  bOwner: number,
  bBounces: number,
  selfX: number,
  selfY: number,
  selfTankId: number,
  selfAlive: boolean,
  hitRadius: number,
  selfImmunityTime: number,
  walls: readonly WallSegment[],
  lookaheadTime: number = 2.0,
  eps: number = 1e-6,
  bouncePushEps: number = 1e-4,
): BulletBounceThreatResult {
  if (!selfAlive) {
    return { threat: 0.0, timeNorm: 1.0 };
  }
  const speed = Math.hypot(bvx, bvy);
  if (speed <= eps || lookaheadTime <= 0.0) {
    return { threat: 0.0, timeNorm: 1.0 };
  }

  const dangerRadius = hitRadius + 32.0;
  let px = bx;
  let py = by;
  let dx = bvx / speed;
  let dy = bvy / speed;
  let remDist = speed * lookaheadTime;
  let timeCursor = 0.0;
  let curAge = bAge;
  let simBounces = bBounces;
  let ignoreIdx = -1;

  let bestCpa = 1e18;
  let bestTime = lookaheadTime;

  for (let segStep = 0; segStep < 3; segStep++) {
    if (remDist <= 1e-6) break;
    const wallRes = rayNearestWall(px, py, dx, dy, remDist, walls, ignoreIdx, eps);
    const segLen = wallRes.hit ? wallRes.t : remDist;

    const rx = px - selfX;
    const ry = py - selfY;
    const sProj = -(rx * dx + ry * dy);
    let sCpa = sProj;
    if (sCpa < 0.0) sCpa = 0.0;
    else if (sCpa > segLen) sCpa = segLen;

    const immuneSeg =
      bOwner === selfTankId &&
      simBounces === 0 &&
      curAge + sCpa / speed < selfImmunityTime;

    if (!immuneSeg) {
      const cpaDist = Math.hypot(rx + dx * sCpa, ry + dy * sCpa);
      const tCpa = timeCursor + sCpa / speed;
      if (cpaDist < bestCpa) {
        bestCpa = cpaDist;
        bestTime = tCpa;
      }
    }

    if (!wallRes.hit) break;

    if (wallRes.t > bouncePushEps) {
      const moveDist = wallRes.t - bouncePushEps;
      px += dx * moveDist;
      py += dy * moveDist;
      timeCursor += moveDist / speed;
      curAge += moveDist / speed;
      remDist -= moveDist;
    } else {
      px += dx * wallRes.t + wallRes.nx * bouncePushEps;
      py += dy * wallRes.t + wallRes.ny * bouncePushEps;
      timeCursor += wallRes.t / speed;
      curAge += wallRes.t / speed;
      remDist -= wallRes.t;
    }

    const dot = dx * wallRes.nx + dy * wallRes.ny;
    dx = dx - 2.0 * dot * wallRes.nx;
    dy = dy - 2.0 * dot * wallRes.ny;
    const norm = Math.hypot(dx, dy);
    if (norm > 1e-12) {
      dx /= norm;
      dy /= norm;
    }
    simBounces++;
    ignoreIdx = wallRes.idx;
  }

  if (bestCpa >= dangerRadius) {
    return { threat: 0.0, timeNorm: 1.0 };
  }

  const threat = Math.min(1.0, Math.max(0.0, 1.0 - bestCpa / dangerRadius));
  const timeNorm = Math.min(1.0, Math.max(0.0, bestTime / lookaheadTime));
  return { threat, timeNorm };
}

export function scanLaikaAim(
  selfX: number,
  selfY: number,
  selfAngle: number,
  enemyX: number,
  enemyY: number,
  enemyVx: number,
  enemyVy: number,
  enemyAlive: boolean,
  tankRadius: number,
  barrelLength: number,
  hitRadius: number,
  bulletSpeed: number,
  minSelfDist: number,
  maxBounces: number,
  maxDist: number,
  maxShotDist: number,
  scanAnglesRad: readonly number[],
  walls: readonly WallSegment[],
  eps: number = 1e-6,
  bouncePushEps: number = 1e-4,
): WideBounceScanResult {
  if (!enemyAlive) {
    return { found: 0, relRad: 0.0, dist: maxDist, bounces: maxBounces };
  }

  const directRel = wrapAngle(Math.atan2(enemyY - selfY, enemyX - selfX) - selfAngle);

  const edDist = Math.hypot(enemyX - selfX, enemyY - selfY);
  const tFlight = Math.min(0.65, edDist / Math.max(1e-6, bulletSpeed));
  const tLead = tFlight * 0.75;
  const leadDx = enemyVx * tLead;
  const leadDy = enemyVy * tLead;
  const leadStep = Math.hypot(leadDx, leadDy);
  let lx = enemyX + leadDx;
  let ly = enemyY + leadDy;
  if (leadStep > 1e-6) {
    const hw = rayNearestWall(
      enemyX,
      enemyY,
      leadDx / leadStep,
      leadDy / leadStep,
      leadStep + tankRadius,
      walls,
      -1,
      eps,
    );
    if (hw.hit) {
      const safeMove = Math.max(0.0, hw.t - tankRadius);
      if (safeMove < leadStep) {
        lx = enemyX + (leadDx / leadStep) * safeMove;
        ly = enemyY + (leadDy / leadStep) * safeMove;
      }
    }
  }
  const leadRel = wrapAngle(Math.atan2(ly - selfY, lx - selfX) - selfAngle);

  const nScan = scanAnglesRad.length;
  const movingFast = Math.hypot(enemyVx, enemyVy) > 10.0;
  const guardRad = 0.06981317007977318; // 4.0 deg

  let found = 0;
  let bestCost = 1e18;
  let bestRel = 0.0;
  let bestDist = maxDist;
  let bestBounces = maxBounces;

  for (let idx = 0; idx < nScan + 2; idx++) {
    let relRad: number;
    let tx: number;
    let ty: number;
    let leadOnly: boolean;
    if (idx < nScan) {
      relRad = scanAnglesRad[idx];
      tx = enemyX;
      ty = enemyY;
      leadOnly = false;
    } else if (idx === nScan) {
      relRad = directRel;
      tx = enemyX;
      ty = enemyY;
      leadOnly = false;
    } else {
      if (!movingFast) continue;
      relRad = leadRel;
      tx = lx;
      ty = ly;
      leadOnly = true;
    }

    const rayAngle = selfAngle + relRad;
    const dx = Math.cos(rayAngle);
    const dy = Math.sin(rayAngle);
    const muzzle = sweepSpawnMuzzle(
      selfX,
      selfY,
      dx,
      dy,
      barrelLength,
      walls,
      8,
      eps,
      bouncePushEps,
    );
    const res = castBounceRay(
      muzzle.x,
      muzzle.y,
      Math.atan2(muzzle.dy, muzzle.dx),
      walls,
      selfX,
      selfY,
      tx,
      ty,
      enemyAlive,
      hitRadius,
      maxBounces,
      maxDist,
      minSelfDist,
      eps,
      bouncePushEps,
    );

    if (res.hitEnemy !== 1 || res.hitSelf !== 0 || res.numBounces > 2 || res.totalDist >= maxShotDist) {
      continue;
    }
    if (res.numBounces >= 1 && Math.abs(relRad) > 1.65) continue;
    if (leadOnly && res.numBounces > 0) continue;

    if (res.numBounces >= 1) {
      const hitFw = rayNearestWall(selfX, selfY, dx, dy, tankRadius + 14.0, walls, -1, eps);
      if (hitFw.hit && hitFw.t < tankRadius + 11.0) continue;
    }

    let safe = true;
    for (const sgn of [-1.0, 1.0]) {
      const ga = rayAngle + sgn * guardRad;
      const gdx = Math.cos(ga);
      const gdy = Math.sin(ga);
      const gMuzzle = sweepSpawnMuzzle(
        selfX,
        selfY,
        gdx,
        gdy,
        barrelLength,
        walls,
        8,
        eps,
        bouncePushEps,
      );
      const gRes = castBounceRay(
        gMuzzle.x,
        gMuzzle.y,
        Math.atan2(gMuzzle.dy, gMuzzle.dx),
        walls,
        selfX,
        selfY,
        enemyX,
        enemyY,
        enemyAlive,
        hitRadius,
        maxBounces,
        maxDist,
        minSelfDist,
        eps,
        bouncePushEps,
      );
      if (gRes.hitSelf === 1) {
        safe = false;
        break;
      }
    }
    if (!safe) continue;

    let cost = res.numBounces * 1000.0 + res.totalDist + Math.abs(relRad) * 25.0;
    if (leadOnly) cost -= 15.0;

    if (cost < bestCost) {
      found = 1;
      bestCost = cost;
      bestRel = relRad;
      bestDist = res.totalDist;
      bestBounces = res.numBounces;
    }
  }

  if (found === 0) {
    return { found: 0, relRad: 0.0, dist: maxDist, bounces: maxBounces };
  }
  return { found: 1, relRad: bestRel, dist: bestDist, bounces: bestBounces };
}

export interface TankState {
  tankId: number;
  x: number;
  y: number;
  angle: number;
  alive: boolean;
  fireCooldownTimer: number;
  activeBullets: number;
  vx: number;
  vy: number;
  lastMove: number;
  lastTurn: number;
  lastFire: number;
}

export interface BulletState {
  ownerId: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  age: number;
  bounces: number;
}

export interface StepResult {
  step: number;
  time: number;
  firedBy: number[];
  hits: Array<[number, number]>;
  hitBounces: number[];
  killedIds: number[];
}

export class PhysicsWorld {
  public maze: Maze;
  public readonly config: GameConfig;
  public readonly dt: number;
  public readonly tankRadius: number;
  public readonly barrelLength: number;
  public readonly forwardSpeed: number;
  public readonly backwardSpeed: number;
  public readonly turnSpeed: number;
  public readonly fireCooldown: number;
  public readonly maxBullets: number;
  public readonly bulletRadius: number;
  public readonly bulletSpeed: number;
  public readonly bulletLifetime: number;
  public readonly selfImmunityTime: number;
  public readonly maxBouncesPerStep: number;
  public readonly wallRayCount: number;
  public readonly wallRayMaxDist: number;
  public readonly bounceRayMaxBounces: number;
  public readonly bounceRayMaxDist: number;
  public readonly eps: number;
  public readonly bouncePushEps: number;
  public readonly collisionIterations: number;
  public readonly hitRadius: number;

  public tanks: TankState[] = [];
  public bullets: BulletState[] = [];
  public stepCount: number = 0;
  public time: number = 0.0;

  constructor(maze: Maze, config: GameConfig = GAME_CONFIG) {
    this.maze = maze;
    this.config = config;

    this.dt = config.simulation.dt;
    this.tankRadius = config.tank.radius;
    this.barrelLength = config.tank.barrel_length;
    this.forwardSpeed = config.tank.forward_speed;
    this.backwardSpeed = config.tank.backward_speed;
    this.turnSpeed = config.tank.turn_speed;
    this.fireCooldown = config.tank.fire_cooldown;
    this.maxBullets = config.tank.max_bullets;

    this.bulletRadius = config.bullet.radius;
    this.bulletSpeed = config.bullet.speed;
    this.bulletLifetime = config.bullet.lifetime;
    this.selfImmunityTime = config.bullet.self_immunity_time;
    this.maxBouncesPerStep = config.bullet.max_bounces_per_step ?? 12;

    this.wallRayCount = config.sensors.wall_ray_count;
    this.wallRayMaxDist = config.sensors.wall_ray_max_dist;
    this.bounceRayMaxBounces = config.sensors.bounce_ray_max_bounces;
    this.bounceRayMaxDist = config.sensors.bounce_ray_max_dist;

    this.eps = config.physics.eps ?? 1e-6;
    this.bouncePushEps = config.physics.bounce_push_eps ?? 1e-4;
    this.collisionIterations = config.physics.collision_iterations ?? 4;

    this.hitRadius = this.tankRadius + this.bulletRadius;
    this.resetDefaultTanks();
  }

  resetDefaultTanks(): void {
    const [x0, y0] = this.maze.cellCenter(0, 0);
    const [x1, y1] = this.maze.cellCenter(this.maze.rows - 1, this.maze.cols - 1);
    this.setTanks([
      {
        tankId: 0,
        x: x0,
        y: y0,
        angle: 0.0,
        alive: true,
        fireCooldownTimer: 0.0,
        activeBullets: 0,
        vx: 0.0,
        vy: 0.0,
        lastMove: 1,
        lastTurn: 1,
        lastFire: 0,
      },
      {
        tankId: 1,
        x: x1,
        y: y1,
        angle: Math.PI,
        alive: true,
        fireCooldownTimer: 0.0,
        activeBullets: 0,
        vx: 0.0,
        vy: 0.0,
        lastMove: 1,
        lastTurn: 1,
        lastFire: 0,
      },
    ]);
  }

  setTanks(tanks: ReadonlyArray<Partial<TankState> & { tankId: number; x: number; y: number; angle: number }>): void {
    this.tanks = tanks.map((t) => ({
      tankId: t.tankId,
      x: t.x,
      y: t.y,
      angle: wrapAngle(t.angle),
      alive: t.alive ?? true,
      fireCooldownTimer: t.fireCooldownTimer ?? 0.0,
      activeBullets: t.activeBullets ?? 0,
      vx: t.vx ?? 0.0,
      vy: t.vy ?? 0.0,
      lastMove: t.lastMove ?? 1,
      lastTurn: t.lastTurn ?? 1,
      lastFire: t.lastFire ?? 0,
    }));
    this.bullets = [];
    this.stepCount = 0;
    this.time = 0.0;
  }

  private syncActiveBulletCounts(): void {
    for (const tank of this.tanks) {
      tank.activeBullets = 0;
    }
    for (const b of this.bullets) {
      if (b.ownerId >= 0 && b.ownerId < this.tanks.length) {
        this.tanks[b.ownerId].activeBullets++;
      }
    }
  }

  private resolveTankTankCollision(): void {
    if (this.tanks.length < 2) return;
    const minDist = 2.0 * this.tankRadius;
    const minDistSq = minDist * minDist;

    for (let i = 0; i < this.tanks.length; i++) {
      const ti = this.tanks[i];
      if (!ti.alive) continue;
      for (let j = i + 1; j < this.tanks.length; j++) {
        const tj = this.tanks[j];
        if (!tj.alive) continue;

        const dx = tj.x - ti.x;
        const dy = tj.y - ti.y;
        const distSq = dx * dx + dy * dy;
        if (distSq < minDistSq) {
          let nx: number;
          let ny: number;
          let overlap: number;
          if (distSq > this.eps * this.eps) {
            const dist = Math.sqrt(distSq);
            overlap = 0.5 * (minDist - dist);
            nx = dx / dist;
            ny = dy / dist;
          } else {
            overlap = 0.5 * minDist;
            nx = 1.0;
            ny = 0.0;
          }
          ti.x -= nx * overlap;
          ti.y -= ny * overlap;
          tj.x += nx * overlap;
          tj.y += ny * overlap;
        }
      }
    }
  }

  private tryFireTank(tank: TankState): { fired: boolean; pointBlankVictim: number | null } {
    if (!tank.alive) return { fired: false, pointBlankVictim: null };
    if (tank.fireCooldownTimer > 1e-9) return { fired: false, pointBlankVictim: null };
    if (tank.activeBullets >= this.maxBullets) return { fired: false, pointBlankVictim: null };

    const dirX = Math.cos(tank.angle);
    const dirY = Math.sin(tank.angle);

    let px = tank.x;
    let py = tank.y;
    let rdx = dirX;
    let rdy = dirY;
    let remaining = this.barrelLength;
    let ignoreIdx = -1;

    for (let iter = 0; iter < 8; iter++) {
      if (remaining <= this.eps) break;
      const wallRes = rayNearestWall(px, py, rdx, rdy, remaining, this.maze.segments, ignoreIdx, this.eps);
      const segLen = wallRes.hit ? wallRes.t : remaining;

      let bestEnemy: number | null = null;
      let bestT = segLen + 1.0;
      for (const other of this.tanks) {
        if (other.tankId === tank.tankId || !other.alive) continue;
        const cRes = segmentCircleHit(px, py, rdx, rdy, segLen, other.x, other.y, this.hitRadius);
        if (cRes.hit && cRes.tEnter < bestT) {
          bestT = cRes.tEnter;
          bestEnemy = other.tankId;
        }
      }

      if (bestEnemy !== null) {
        tank.fireCooldownTimer = this.fireCooldown;
        return { fired: true, pointBlankVictim: bestEnemy };
      }

      if (!wallRes.hit) break;

      if (wallRes.t > this.bouncePushEps) {
        const moveDist = wallRes.t - this.bouncePushEps;
        px += rdx * moveDist;
        py += rdy * moveDist;
        remaining -= moveDist;
      } else {
        px += rdx * wallRes.t + wallRes.nx * this.bouncePushEps;
        py += rdy * wallRes.t + wallRes.ny * this.bouncePushEps;
        remaining -= wallRes.t;
      }

      const dot = rdx * wallRes.nx + rdy * wallRes.ny;
      rdx = rdx - 2.0 * dot * wallRes.nx;
      rdy = rdy - 2.0 * dot * wallRes.ny;
      const norm = Math.hypot(rdx, rdy);
      if (norm > 1e-12) {
        rdx /= norm;
        rdy /= norm;
      }
      ignoreIdx = wallRes.idx;
    }

    const muzzle = sweepSpawnMuzzle(
      tank.x,
      tank.y,
      dirX,
      dirY,
      this.barrelLength,
      this.maze.segments,
      8,
      this.eps,
      this.bouncePushEps,
    );

    this.bullets.push({
      ownerId: tank.tankId,
      x: muzzle.x,
      y: muzzle.y,
      vx: muzzle.dx * this.bulletSpeed,
      vy: muzzle.dy * this.bulletSpeed,
      age: 0.0,
      bounces: 0,
    });
    tank.fireCooldownTimer = this.fireCooldown;
    tank.activeBullets++;
    return { fired: true, pointBlankVictim: null };
  }

  step(actions: ReadonlyArray<ReadonlyArray<number>>): StepResult {
    if (actions.length !== this.tanks.length) {
      throw new Error(`Expected ${this.tanks.length} actions, got ${actions.length}`);
    }

    const walls = this.maze.segments;
    const dt = this.dt;
    const prevXs = this.tanks.map((t) => t.x);
    const prevYs = this.tanks.map((t) => t.y);

    // 1. Update cooldowns, tank movement and rotation
    for (let idx = 0; idx < this.tanks.length; idx++) {
      const tank = this.tanks[idx];
      if (tank.fireCooldownTimer > 0.0) {
        tank.fireCooldownTimer = Math.max(0.0, tank.fireCooldownTimer - dt);
      }
      if (!tank.alive) continue;

      const moveAct = Math.trunc(actions[idx][0]);
      const turnAct = Math.trunc(actions[idx][1]);
      const fireAct = Math.trunc(actions[idx][2]);
      tank.lastMove = moveAct;
      tank.lastTurn = turnAct;
      tank.lastFire = fireAct;
      if (turnAct === 0) {
        tank.angle = wrapAngle(tank.angle - this.turnSpeed * dt);
      } else if (turnAct === 2) {
        tank.angle = wrapAngle(tank.angle + this.turnSpeed * dt);
      }

      let speed = 0.0;
      if (moveAct === 2) speed = this.forwardSpeed;
      else if (moveAct === 0) speed = -this.backwardSpeed;

      if (speed !== 0.0) {
        tank.x += Math.cos(tank.angle) * speed * dt;
        tank.y += Math.sin(tank.angle) * speed * dt;
      }
    }

    // 2. Resolve tank-tank and tank-wall collisions
    this.resolveTankTankCollision();
    const maxX = this.maze.width - this.tankRadius;
    const maxY = this.maze.height - this.tankRadius;
    for (let idx = 0; idx < this.tanks.length; idx++) {
      const tank = this.tanks[idx];
      if (!tank.alive) {
        tank.vx = 0.0;
        tank.vy = 0.0;
        continue;
      }
      const [tx, ty] = resolveCircleWalls(
        tank.x,
        tank.y,
        this.tankRadius,
        walls,
        this.collisionIterations,
        this.eps,
      );
      tank.x = Math.max(this.tankRadius, Math.min(maxX, tx));
      tank.y = Math.max(this.tankRadius, Math.min(maxY, ty));
      tank.vx = (tank.x - prevXs[idx]) / dt;
      tank.vy = (tank.y - prevYs[idx]) / dt;
    }

    // 3. Advance existing bullets continuously
    const tankXs = this.tanks.map((t) => t.x);
    const tankYs = this.tanks.map((t) => t.y);
    const tankAlives = this.tanks.map((t) => t.alive);

    const hits: Array<[number, number]> = [];
    const hitBounces: number[] = [];
    const survivingBullets: BulletState[] = [];

    for (const bullet of this.bullets) {
      const res = advanceBulletStep(
        bullet.x,
        bullet.y,
        bullet.vx,
        bullet.vy,
        bullet.age,
        bullet.ownerId,
        dt,
        walls,
        tankXs,
        tankYs,
        tankAlives,
        this.hitRadius,
        this.selfImmunityTime,
        this.maxBouncesPerStep,
        this.eps,
        this.bouncePushEps,
      );

      if (res.hitTankId >= 0) {
        if (res.age <= this.bulletLifetime + 1e-9) {
          hits.push([bullet.ownerId, res.hitTankId]);
          hitBounces.push(bullet.bounces + res.bounces);
        }
        continue;
      }

      if (res.age >= this.bulletLifetime - 1e-9) {
        continue;
      }

      bullet.x = res.x;
      bullet.y = res.y;
      bullet.vx = res.vx;
      bullet.vy = res.vy;
      bullet.age = res.age;
      bullet.bounces += res.bounces;
      survivingBullets.push(bullet);
    }
    this.bullets = survivingBullets;

    // 4. Fire new bullets
    this.syncActiveBulletCounts();
    const firedBy: number[] = [];
    for (let idx = 0; idx < this.tanks.length; idx++) {
      const tank = this.tanks[idx];
      if (Math.trunc(actions[idx][2]) === 1) {
        const fireRes = this.tryFireTank(tank);
        if (fireRes.fired) {
          firedBy.push(tank.tankId);
        }
        if (fireRes.pointBlankVictim !== null) {
          hits.push([tank.tankId, fireRes.pointBlankVictim]);
          hitBounces.push(0);
        }
      }
    }

    // 5. Apply all hits simultaneously
    const killedSet = new Set<number>();
    for (const [, victimId] of hits) {
      if (victimId >= 0 && victimId < this.tanks.length) {
        this.tanks[victimId].alive = false;
        killedSet.add(victimId);
      }
    }

    this.syncActiveBulletCounts();
    this.stepCount++;
    this.time += dt;

    return {
      step: this.stepCount,
      time: this.time,
      firedBy,
      hits,
      hitBounces,
      killedIds: Array.from(killedSet).sort((a, b) => a - b),
    };
  }

  castWallRaysFromTank(tankId: number): number[] {
    const tank = this.tanks[tankId];
    return castWallRays(
      tank.x,
      tank.y,
      tank.angle,
      this.wallRayCount,
      this.wallRayMaxDist,
      this.maze.segments,
      this.eps,
    );
  }

  traceBounceRayFromTank(
    tankId: number,
    relAngleRad: number = 0.0,
    hitRadius?: number,
  ): BounceRayTrace {
    const selfTank = this.tanks[tankId];
    const enemyTank = this.tanks.length >= 2 ? this.tanks[1 - tankId] : null;
    const rayAngle = selfTank.angle + relAngleRad;
    const dx = Math.cos(rayAngle);
    const dy = Math.sin(rayAngle);

    const muzzle = sweepSpawnMuzzle(
      selfTank.x,
      selfTank.y,
      dx,
      dy,
      this.barrelLength,
      this.maze.segments,
      8,
      this.eps,
      this.bouncePushEps,
    );
    const effectiveAngle = Math.atan2(muzzle.dy, muzzle.dx);
    const rHit = hitRadius === undefined ? this.hitRadius : hitRadius;
    const minSelfDist = this.selfImmunityTime * this.bulletSpeed;

    return traceBounceRay(
      muzzle.x,
      muzzle.y,
      effectiveAngle,
      this.maze.segments,
      selfTank.x,
      selfTank.y,
      enemyTank !== null ? enemyTank.x : -1e9,
      enemyTank !== null ? enemyTank.y : -1e9,
      enemyTank !== null ? enemyTank.alive : false,
      rHit,
      this.bounceRayMaxBounces,
      this.bounceRayMaxDist,
      minSelfDist,
      this.eps,
      this.bouncePushEps,
    );
  }

  castBounceRayFromTank(
    tankId: number,
    relAngleRad: number = 0.0,
    hitRadius?: number,
  ): BounceRayResult {
    const trace = this.traceBounceRayFromTank(tankId, relAngleRad, hitRadius);
    return {
      hitEnemy: trace.hitEnemy,
      hitSelf: trace.hitSelf,
      totalDist: trace.totalDist,
      numBounces: trace.numBounces,
    };
  }

  scanBestBounceShotFromTank(
    tankId: number,
    maxShotDist: number = 520.0,
  ): WideBounceScanResult {
    const selfTank = this.tanks[tankId];
    const enemyTank = this.tanks.length >= 2 ? this.tanks[1 - tankId] : null;
    const minSelfDist = this.selfImmunityTime * this.bulletSpeed;
    return scanBestBounceShot(
      selfTank.x,
      selfTank.y,
      selfTank.angle,
      enemyTank !== null ? enemyTank.x : -1e9,
      enemyTank !== null ? enemyTank.y : -1e9,
      enemyTank !== null ? enemyTank.alive : false,
      this.barrelLength,
      this.hitRadius,
      minSelfDist,
      this.bounceRayMaxBounces,
      this.bounceRayMaxDist,
      maxShotDist,
      WIDE_SCAN_ANGLES_RAD,
      this.maze.segments,
      this.eps,
      this.bouncePushEps,
    );
  }

  computePredictiveDodgeFromTank(tankId: number): PredictiveDodgeResult {
    const selfTank = this.tanks[tankId];
    if (this.bullets.length === 0) {
      return { urgency: 0.0, ux: 0.0, uy: 0.0 };
    }
    return computePredictiveDodgeVector(
      selfTank.x,
      selfTank.y,
      this.tankRadius,
      this.hitRadius,
      this.selfImmunityTime,
      tankId,
      this.bullets,
      this.maze.segments,
      this.eps,
      this.bouncePushEps,
    );
  }

  scanLaikaAimFromTank(
    tankId: number,
    enemyVx: number = 0.0,
    enemyVy: number = 0.0,
    maxShotDist: number = 620.0,
  ): WideBounceScanResult {
    const selfTank = this.tanks[tankId];
    const enemyTank = this.tanks.length >= 2 ? this.tanks[1 - tankId] : null;
    const minSelfDist = this.selfImmunityTime * this.bulletSpeed;
    return scanLaikaAim(
      selfTank.x,
      selfTank.y,
      selfTank.angle,
      enemyTank !== null ? enemyTank.x : -1e9,
      enemyTank !== null ? enemyTank.y : -1e9,
      enemyVx,
      enemyVy,
      enemyTank !== null ? enemyTank.alive : false,
      this.tankRadius,
      this.barrelLength,
      this.hitRadius,
      this.bulletSpeed,
      minSelfDist,
      this.bounceRayMaxBounces,
      this.bounceRayMaxDist,
      maxShotDist,
      LAIKA_SCAN_ANGLES_RAD,
      this.maze.segments,
      this.eps,
      this.bouncePushEps,
    );
  }

  computeBulletBounceThreatFromTank(
    bullet: BulletState,
    tankId: number,
    lookaheadTime: number = 2.0,
  ): BulletBounceThreatResult {
    const selfTank = this.tanks[tankId];
    return computeBulletBounceThreat(
      bullet.x,
      bullet.y,
      bullet.vx,
      bullet.vy,
      bullet.age,
      bullet.ownerId,
      bullet.bounces,
      selfTank.x,
      selfTank.y,
      tankId,
      selfTank.alive,
      this.hitRadius,
      this.selfImmunityTime,
      this.maze.segments,
      lookaheadTime,
      this.eps,
      this.bouncePushEps,
    );
  }

  isShotSafeCone(
    tankId: number,
    guardRad: number = 0.06981317007977318,
  ): boolean {
    const selfTank = this.tanks[tankId];
    if (!selfTank.alive) return false;
    const dx = Math.cos(selfTank.angle);
    const dy = Math.sin(selfTank.angle);
    const hitFw = rayNearestWall(
      selfTank.x,
      selfTank.y,
      dx,
      dy,
      this.tankRadius + 14.0,
      this.maze.segments,
      -1,
      this.eps,
    );
    if (hitFw.hit && hitFw.t < this.tankRadius + 11.0) {
      return false;
    }
    for (const rel of [0.0, -guardRad, guardRad]) {
      const res = this.castBounceRayFromTank(tankId, rel);
      if (res.hitSelf === 1) return false;
    }
    return true;
  }
}
