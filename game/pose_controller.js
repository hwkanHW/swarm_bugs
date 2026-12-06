// Executed inside the game's closure by game_source.cjs.
function setPoseTargets(poses, now = performance.now()) {
  if (!Array.isArray(poses) || poses.length !== 3 ||
      poses.some(p => !Array.isArray(p) || ![2,3,5].includes(p.length) || !p.every(Number.isFinite) ||
        (p.length === 5 && (![0,1].includes(p[3]) || ![0,1].includes(p[4]))))) {
    throw new Error('Expected three finite position, pose or pose/ability targets.');
  }
  drones.forEach((drone, i) => {
    const [x, y, angle] = poses[i];
    drone.ruleControl = poses[i].length === 2;
    drone.targetPose = drone.active ? [Math.max(0, Math.min(1, x)), Math.max(0, Math.min(1, y))] : null;
    if (drone.targetPose && !drone.ruleControl) drone.targetPose.push(Math.atan2(Math.sin(angle),Math.cos(angle)));
    drone.targetFireMode = drone.active && poses[i].length === 5 ? Boolean(poses[i][3]) : null;
    const avoiding = formation?.reactiveControl && (drone.retreat || drone.dashing);
    if (drone.active && !avoiding && poses[i].length === 5 && poses[i][4] === 1 && now >= drone.dashReadyAt) {
      const dx = bound(drone.targetPose[0]*innerWidth,innerWidth)-drone.x;
      const dy = bound(drone.targetPose[1]*innerHeight,innerHeight)-drone.y;
      const direction = Math.hypot(dx,dy) > 1e-6 ? Math.atan2(dy,dx) : drone.targetPose[2];
      drone.x = bound(drone.x+80*Math.cos(direction),innerWidth);
      drone.y = bound(drone.y+80*Math.sin(direction),innerHeight);
      drone.dashReadyAt = now+10000;
    }
    drone.prey = null;
    if (!formation?.reactiveControl) {
      drone.retreat = null;
      drone.dashing = false;
      drone.projectileHoldUntil = 0;
    }
  });
}

function aimByRules(drone,now,dt,previous,dx,dy) {
  const enemy = nearest(drone.x,drone.y);
  const moving = Math.hypot(dx,dy) > 1e-6;
  if (!enemy) {
    if (moving) drone.bearing = Math.atan2(dy,dx);
    return;
  }
  updateFireMode(drone,now,enemy,moving ? dx : Math.cos(drone.bearing),moving ? dy : Math.sin(drone.bearing));
  const start = previous?.get(enemy);
  const lead = start && dt > 0 ? Math.min(.2,Math.hypot(enemy.x-drone.x,enemy.y-drone.y)/hunterPelletSpeed(drone))/dt : 0;
  const x = enemy.x+(start ? enemy.x-start.x : 0)*lead;
  const y = enemy.y+(start ? enemy.y-start.y : 0)*lead;
  const angle = Math.atan2(y-drone.y,x-drone.x)-(drone.rearFire ? Math.PI : 0);
  drone.bearing = Math.atan2(Math.sin(angle),Math.cos(angle));
}

function followPose(drone, now, dt, previous) {
  const target = drone.targetPose;
  const progress = upgradeProgress(drone.kills);
  if (formation?.reactiveControl && drone.ruleControl) blinkByRules(drone,now,250*(1+.5*progress),previous);
  const oldX = drone.x, oldY = drone.y;
  if (formation?.reactiveControl && drone.retreat) {
    drone.retreat.x = bound(drone.retreat.x,innerWidth);
    drone.retreat.y = bound(drone.retreat.y,innerHeight);
  }
  let avoided = false;
  if (formation?.reactiveControl) {
    const speed = 250*(1+.5*progress);
    evade(drone,now,dt*speed,true);
    planProjectileDodge(drone,now,speed);
    avoided = moveRetreat(drone,dt*speed,now);
  }
  if (avoided) {
    if (drone.x !== oldX || drone.y !== oldY) {
      drone.bearing = Math.atan2(drone.y-oldY,drone.x-oldX);
    }
  } else if (target) {
    const x = bound(target[0]*innerWidth, innerWidth);
    const y = bound(target[1]*innerHeight, innerHeight);
    const dx = x-drone.x, dy = y-drone.y;
    const distance = Math.hypot(dx, dy);
    // Slow down near the target and stop without crossing it.
    const travel = Math.min(distance, dt*Math.min(250*(1+.5*progress), 4*distance));
    const fraction = distance > .5 ? travel/distance : 1;
    drone.x += dx*fraction;
    drone.y += dy*fraction;
    // Use the shorter angular path, including across the -pi/pi boundary.
    if (!drone.ruleControl) {
      const error = Math.atan2(Math.sin(target[2]-drone.bearing), Math.cos(target[2]-drone.bearing));
      const turn = Math.max(-2*Math.PI*dt, Math.min(2*Math.PI*dt, error));
      drone.bearing = Math.atan2(Math.sin(drone.bearing+turn), Math.cos(drone.bearing+turn));
    }
  }
  if (drone.ruleControl) {
    aimByRules(drone,now,dt,previous,drone.x-oldX,drone.y-oldY);
  } else if (drone.targetFireMode == null) {
    updateFireMode(drone, now, nearest(drone.x,drone.y),
      Math.cos(drone.bearing),Math.sin(drone.bearing));
  } else if (now >= drone.switchReadyAt && drone.rearFire !== drone.targetFireMode) {
    drone.rearFire = drone.targetFireMode;
    drone.switchReadyAt = now+fireModeCooldown;
  }
  fireDrone(drone, now, progress);
  drawDrone(drone, now);
}
