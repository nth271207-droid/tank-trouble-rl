import {
  type BounceRayTrace,
  type BulletState,
  PhysicsWorld,
  TWO_PI,
  rayNearestWall,
  wrapAngle,
} from './physics';

export const OBS_DIM = 104;

function toEgo(vx: number, vy: number, cosA: number, sinA: number): [number, number] {
  return [vx * cosA + vy * sinA, -vx * sinA + vy * cosA];
}

function clamp(val: number, minVal: number, maxVal: number): number {
  return Math.max(minVal, Math.min(maxVal, val));
}

export function extractObservation(
  world: PhysicsWorld,
  tankId: number,
  useBounceRaycast: boolean = true,
): Float32Array {
  const obs = new Float32Array(OBS_DIM);
  const selfTank = world.tanks[tankId];
  const enemyTank = world.tanks.length >= 2 ? world.tanks[1 - tankId] : null;

  const cosA = Math.cos(selfTank.angle);
  const sinA = Math.sin(selfTank.angle);
  const worldDiag = Math.max(1e-6, Math.hypot(world.maze.width, world.maze.height));

  // 1. [0:12] Wall Raycast (12 dims)
  const wallDists = world.castWallRaysFromTank(tankId);
  const maxWallDist = Math.max(1e-6, world.wallRayMaxDist);
  const nWall = Math.min(12, wallDists.length);
  for (let i = 0; i < nWall; i++) {
    obs[i] = clamp(wallDists[i] / maxWallDist, 0.0, 1.0);
  }

  // 2. [12:24] Bounce Raycast (12 dims = 3 rays x 4 values)
  if (useBounceRaycast) {
    const anglesDeg = world.config.sensors.bounce_ray_angles_deg;
    const maxBDist = Math.max(1e-6, world.bounceRayMaxDist);
    const maxBCnt = Math.max(1.0, world.bounceRayMaxBounces);
    const count = Math.min(3, anglesDeg.length);
    for (let i = 0; i < count; i++) {
      const res = world.castBounceRayFromTank(tankId, (anglesDeg[i] * Math.PI) / 180.0);
      const base = 12 + 4 * i;
      obs[base + 0] = res.hitEnemy ? 1.0 : 0.0;
      obs[base + 1] = res.hitSelf ? 1.0 : 0.0;
      obs[base + 2] = clamp(res.totalDist / maxBDist, 0.0, 1.0);
      obs[base + 3] = clamp(res.numBounces / maxBCnt, 0.0, 1.0);
    }
  }

  // 3. [24:31] BFS/A* Navigation & Enemy Info (7 dims)
  if (enemyTank !== null && enemyTank.alive) {
    const [bfsDx, bfsDy, bfsCellDist] = world.maze.getBfsDirection(
      selfTank.x,
      selfTank.y,
      enemyTank.x,
      enemyTank.y,
    );
    const [bfsEgoX, bfsEgoY] = toEgo(bfsDx, bfsDy, cosA, sinA);
    obs[24] = clamp(bfsEgoX, -1.0, 1.0);
    obs[25] = clamp(bfsEgoY, -1.0, 1.0);
    obs[26] =
      bfsCellDist < 0
        ? 1.0
        : clamp(bfsCellDist / Math.max(1.0, world.maze.numCells), 0.0, 1.0);

    const dxE = enemyTank.x - selfTank.x;
    const dyE = enemyTank.y - selfTank.y;
    const [egoEx, egoEy] = toEgo(dxE, dyE, cosA, sinA);
    obs[27] = clamp(egoEx / worldDiag, -1.0, 1.0);
    obs[28] = clamp(egoEy / worldDiag, -1.0, 1.0);
    obs[29] = clamp(wrapAngle(enemyTank.angle - selfTank.angle) / Math.PI, -1.0, 1.0);

    const directDist = Math.hypot(dxE, dyE);
    if (directDist <= 1e-6) {
      obs[30] = 1.0;
    } else {
      const losHit = rayNearestWall(
        selfTank.x,
        selfTank.y,
        dxE / directDist,
        dyE / directDist,
        directDist,
        world.maze.segments,
        -1,
        world.eps,
      );
      obs[30] = losHit.hit && losHit.t < directDist - 1e-4 ? 0.0 : 1.0;
    }
  }

  // 4. [31:55] Top 4 Dangerous Bullets (24 dims = 4 x 6)
  const topK = world.config.sensors.top_bullets_count;
  const bSpeed = Math.max(1e-6, world.bulletSpeed);
  interface RankedBullet {
    dangerScore: number;
    dist: number;
    rx: number;
    ry: number;
    vx: number;
    vy: number;
    cpaDist: number;
    approaching: number;
    bullet: BulletState;
  }
  const ranked: RankedBullet[] = [];

  for (const b of world.bullets) {
    const rx = b.x - selfTank.x;
    const ry = b.y - selfTank.y;
    const dist = Math.hypot(rx, ry);
    const vSq = b.vx * b.vx + b.vy * b.vy;
    const dot = rx * b.vx + ry * b.vy;
    const approaching = -dot > 0.0 ? 1.0 : 0.0;
    const tCpa = Math.min(1.5, Math.max(0.0, -dot / Math.max(vSq, 1e-9)));
    const cpaDist = Math.hypot(rx + b.vx * tCpa, ry + b.vy * tCpa);
    const dangerScore = cpaDist + (approaching > 0.0 ? 0.0 : 0.5 * worldDiag) + 0.15 * dist;
    ranked.push({
      dangerScore,
      dist,
      rx,
      ry,
      vx: b.vx,
      vy: b.vy,
      cpaDist,
      approaching,
      bullet: b,
    });
  }

  ranked.sort((a, b) => (a.dangerScore !== b.dangerScore ? a.dangerScore - b.dangerScore : a.dist - b.dist));

  for (let k = 0; k < topK; k++) {
    const base = 31 + 6 * k;
    if (k < ranked.length) {
      const item = ranked[k];
      const [egoRx, egoRy] = toEgo(item.rx, item.ry, cosA, sinA);
      const [egoVx, egoVy] = toEgo(item.vx, item.vy, cosA, sinA);
      obs[base + 0] = clamp(egoRx / worldDiag, -1.0, 1.0);
      obs[base + 1] = clamp(egoRy / worldDiag, -1.0, 1.0);
      obs[base + 2] = clamp(egoVx / bSpeed, -1.0, 1.0);
      obs[base + 3] = clamp(egoVy / bSpeed, -1.0, 1.0);
      obs[base + 4] = clamp(item.cpaDist / worldDiag, 0.0, 1.0);
      obs[base + 5] = item.approaching;
    } else {
      obs[base + 4] = 1.0;
    }
  }

  // 5. [55:58] Self Status (3 dims)
  obs[55] = clamp(
    (world.maxBullets - selfTank.activeBullets) / Math.max(1.0, world.maxBullets),
    0.0,
    1.0,
  );
  obs[56] = clamp(selfTank.fireCooldownTimer / Math.max(1e-9, world.fireCooldown), 0.0, 1.0);
  const canFire =
    selfTank.alive &&
    selfTank.activeBullets < world.maxBullets &&
    selfTank.fireCooldownTimer <= 1e-9;
  obs[57] = canFire ? 1.0 : 0.0;

  // 6. [58:62] Wide Bounce Aim Scanner (+/-90 deg + direct angle, 4 dims)
  if (useBounceRaycast) {
    const scan = world.scanBestBounceShotFromTank(tankId, 520.0);
    if (scan.found === 1) {
      obs[58] = 1.0;
      obs[59] = clamp(scan.relRad / Math.PI, -1.0, 1.0);
      obs[60] = clamp(scan.dist / Math.max(1e-6, world.bounceRayMaxDist), 0.0, 1.0);
      obs[61] = clamp(scan.bounces / Math.max(1.0, world.bounceRayMaxBounces), 0.0, 1.0);
    } else {
      obs[58] = 0.0;
      obs[59] = 0.0;
      obs[60] = 1.0;
      obs[61] = 1.0;
    }
  }

  // 7. [62:66] Top-4 Bullet Direct Line-of-Sight Flags (4 dims)
  const nLos = Math.min(4, ranked.length);
  for (let k = 0; k < nLos; k++) {
    const item = ranked[k];
    if (item.dist <= 1e-6) {
      obs[62 + k] = 1.0;
    } else {
      const hitW = rayNearestWall(
        selfTank.x + item.rx,
        selfTank.y + item.ry,
        -item.rx / item.dist,
        -item.ry / item.dist,
        item.dist,
        world.maze.segments,
        -1,
        world.eps,
      );
      obs[62 + k] = hitW.hit && hitW.t < item.dist - 2.0 ? 0.0 : 1.0;
    }
  }

  // 8. [66:69] 1-2 Bounce Predictive Dodge Vector (urgency, ego_x, ego_y)
  const dodge = world.computePredictiveDodgeFromTank(tankId);
  const [dodgeEx, dodgeEy] = toEgo(dodge.ux, dodge.uy, cosA, sinA);
  obs[66] = clamp(dodge.urgency, 0.0, 1.0);
  obs[67] = clamp(dodgeEx, -1.0, 1.0);
  obs[68] = clamp(dodgeEy, -1.0, 1.0);

  // 9. [69:71] Enemy Ego-Centric Velocity (2 dims)
  const fwdSpd = Math.max(1e-6, world.forwardSpeed);
  if (enemyTank !== null && enemyTank.alive) {
    const [evx, evy] = toEgo(enemyTank.vx, enemyTank.vy, cosA, sinA);
    obs[69] = clamp(evx / fwdSpd, -1.0, 1.0);
    obs[70] = clamp(evy / fwdSpd, -1.0, 1.0);
  }

  // 10. [71:74] Laika Safe Lead+Ricochet Aim Scanner (3 dims)
  if (useBounceRaycast) {
    const rawEvx = enemyTank !== null && enemyTank.alive ? enemyTank.vx : 0.0;
    const rawEvy = enemyTank !== null && enemyTank.alive ? enemyTank.vy : 0.0;
    const laikaScan = world.scanLaikaAimFromTank(tankId, rawEvx, rawEvy, 620.0);
    if (laikaScan.found === 1) {
      obs[71] = 1.0;
      obs[72] = clamp(laikaScan.relRad / Math.PI, -1.0, 1.0);
      obs[73] = clamp(laikaScan.dist / Math.max(1e-6, world.bounceRayMaxDist), 0.0, 1.0);
    } else {
      obs[71] = 0.0;
      obs[72] = 0.0;
      obs[73] = 1.0;
    }
  }

  // 11. [74:76] Self Previous Action (2 dims)
  obs[74] = clamp(selfTank.lastMove - 1, -1.0, 1.0);
  obs[75] = clamp(selfTank.lastTurn - 1, -1.0, 1.0);

  // 12. [76:88] Extra Dangerous Bullets #5 & #6 (2 x 6 = 12 dims)
  for (let idxExtra = 0; idxExtra < 2; idxExtra++) {
    const k = 4 + idxExtra;
    const base = 76 + 6 * idxExtra;
    if (k < ranked.length) {
      const item = ranked[k];
      const [egoRx, egoRy] = toEgo(item.rx, item.ry, cosA, sinA);
      const [egoVx, egoVy] = toEgo(item.vx, item.vy, cosA, sinA);
      obs[base + 0] = clamp(egoRx / worldDiag, -1.0, 1.0);
      obs[base + 1] = clamp(egoRy / worldDiag, -1.0, 1.0);
      obs[base + 2] = clamp(egoVx / bSpeed, -1.0, 1.0);
      obs[base + 3] = clamp(egoVy / bSpeed, -1.0, 1.0);
      obs[base + 4] = clamp(item.cpaDist / worldDiag, 0.0, 1.0);
      obs[base + 5] = item.approaching;
    } else {
      obs[base + 4] = 1.0;
    }
  }

  // 13. [88:96] Top-4 Bullets 0-2 Bounce Threat Radar (4 x 2 = 8 dims)
  for (let k = 0; k < 4; k++) {
    const base = 88 + 2 * k;
    if (k < ranked.length) {
      const res = world.computeBulletBounceThreatFromTank(ranked[k].bullet, tankId, 2.0);
      obs[base + 0] = clamp(res.threat, 0.0, 1.0);
      obs[base + 1] = clamp(res.timeNorm, 0.0, 1.0);
    } else {
      obs[base + 0] = 0.0;
      obs[base + 1] = 1.0;
    }
  }

  // 14. [96:104] Tactical Combat & Safety Awareness (8 dims)
  if (enemyTank !== null && enemyTank.alive) {
    const enemyCanFire =
      enemyTank.activeBullets < world.maxBullets && enemyTank.fireCooldownTimer <= 1e-9;
    obs[96] = enemyCanFire ? 1.0 : 0.0;
    obs[97] = clamp(enemyTank.fireCooldownTimer / Math.max(1e-9, world.fireCooldown), 0.0, 1.0);
    obs[98] = clamp(enemyTank.activeBullets / Math.max(1.0, world.maxBullets), 0.0, 1.0);
    if (useBounceRaycast) {
      const eRay = world.castBounceRayFromTank(1 - tankId, 0.0);
      obs[99] =
        eRay.hitEnemy === 1 && eRay.hitSelf === 0 && eRay.numBounces <= 2 && eRay.totalDist < 620.0
          ? 1.0
          : 0.0;
    } else {
      obs[99] = 0.0;
    }
    const toSelfAng = Math.atan2(selfTank.y - enemyTank.y, selfTank.x - enemyTank.x);
    obs[100] = clamp(Math.cos(wrapAngle(enemyTank.angle - toSelfAng)), -1.0, 1.0);
  } else {
    obs[96] = 0.0;
    obs[97] = 1.0;
    obs[98] = 0.0;
    obs[99] = 0.0;
    obs[100] = 0.0;
  }

  if (useBounceRaycast) {
    obs[101] = world.isShotSafeCone(tankId) ? 1.0 : 0.0;
  } else {
    obs[101] = 0.0;
  }

  const [selfFwdEgo] = toEgo(selfTank.vx, selfTank.vy, cosA, sinA);
  obs[102] = clamp(selfFwdEgo / fwdSpd, -1.0, 1.0);
  if (useBounceRaycast) {
    obs[103] = canFire && obs[101] > 0.5 && obs[12] > 0.5 && obs[13] < 0.5 ? 1.0 : 0.0;
  } else {
    obs[103] = 0.0;
  }

  for (let i = 0; i < OBS_DIM; i++) {
    obs[i] = clamp(obs[i], -1.0, 1.0);
  }
  return obs;
}

export interface XRayTelemetry {
  tankId: number;
  wallRays: Array<{ x1: number; y1: number; x2: number; y2: number; dist: number }>;
  bounceRays: BounceRayTrace[];
  bfsDir: { x: number; y: number; distCells: number } | null;
  dangerBullets: Array<{ bullet: BulletState; cpaDist: number; approaching: boolean }>;
  dodgeVector: { urgency: number; x: number; y: number };
}

export function extractXRayTelemetry(world: PhysicsWorld, tankId: number): XRayTelemetry {
  const selfTank = world.tanks[tankId];
  const enemyTank = world.tanks.length >= 2 ? world.tanks[1 - tankId] : null;
  const worldDiag = Math.max(1e-6, Math.hypot(world.maze.width, world.maze.height));

  const wallDists = world.castWallRaysFromTank(tankId);
  const stepAng = TWO_PI / world.wallRayCount;
  const wallRays = wallDists.map((dist, idx) => {
    const ang = selfTank.angle + idx * stepAng;
    return {
      x1: selfTank.x,
      y1: selfTank.y,
      x2: selfTank.x + Math.cos(ang) * dist,
      y2: selfTank.y + Math.sin(ang) * dist,
      dist,
    };
  });

  const bounceRays = world.config.sensors.bounce_ray_angles_deg.slice(0, 3).map((deg) =>
    world.traceBounceRayFromTank(tankId, (deg * Math.PI) / 180.0),
  );

  let bfsDir: { x: number; y: number; distCells: number } | null = null;
  if (enemyTank !== null && enemyTank.alive) {
    const [dx, dy, distCells] = world.maze.getBfsDirection(
      selfTank.x,
      selfTank.y,
      enemyTank.x,
      enemyTank.y,
    );
    bfsDir = { x: dx, y: dy, distCells };
  }

  const rankedBullets = world.bullets
    .map((bullet) => {
      const rx = bullet.x - selfTank.x;
      const ry = bullet.y - selfTank.y;
      const dist = Math.hypot(rx, ry);
      const vSq = bullet.vx * bullet.vx + bullet.vy * bullet.vy;
      const dot = rx * bullet.vx + ry * bullet.vy;
      const approaching = -dot > 0.0;
      const tCpa = Math.min(1.5, Math.max(0.0, -dot / Math.max(vSq, 1e-9)));
      const cpaDist = Math.hypot(rx + bullet.vx * tCpa, ry + bullet.vy * tCpa);
      const dangerScore = cpaDist + (approaching ? 0.0 : 0.5 * worldDiag) + 0.15 * dist;
      return { bullet, cpaDist, approaching, dangerScore, dist };
    })
    .sort((a, b) => (a.dangerScore !== b.dangerScore ? a.dangerScore - b.dangerScore : a.dist - b.dist))
    .slice(0, world.config.sensors.top_bullets_count)
    .map(({ bullet, cpaDist, approaching }) => ({ bullet, cpaDist, approaching }));

  const dodge = world.computePredictiveDodgeFromTank(tankId);

  return {
    tankId,
    wallRays,
    bounceRays,
    bfsDir,
    dangerBullets: rankedBullets,
    dodgeVector: { urgency: dodge.urgency, x: dodge.ux, y: dodge.uy },
  };
}
