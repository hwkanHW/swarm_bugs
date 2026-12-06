// Predict two moving-point paths, including the stationary tail after a dodge ends.
function projectilePathRisk(drone, goal, speed, incoming) {
  const horizon = .6;
  const dx = goal.x-drone.x, dy = goal.y-drone.y;
  const distance = Math.hypot(dx,dy);
  const movingTime = speed > 0 ? Math.min(horizon,distance/speed) : 0;
  const vx = distance > 0 ? dx/distance*speed : 0;
  const vy = distance > 0 ? dy/distance*speed : 0;
  const end = {x:drone.x+vx*movingTime,y:drone.y+vy*movingTime};
  let clearance = Infinity, threatTime = Infinity;
  for (const shot of incoming) {
    const projectileSpeed = shotSpeed(shot);
    for (let segment=0;segment<2;segment++) {
      const start = segment === 0 ? 0 : movingTime;
      const duration = segment === 0 ? movingTime : horizon-movingTime;
      const ownVX = segment === 0 ? vx : 0, ownVY = segment === 0 ? vy : 0;
      if (duration <= 0) continue;
      const ownX = start === 0 ? drone.x : end.x;
      const ownY = start === 0 ? drone.y : end.y;
      const rx = shot.x+shot.ux*projectileSpeed*start-ownX;
      const ry = shot.y+shot.uy*projectileSpeed*start-ownY;
      const rvx = shot.ux*projectileSpeed-ownVX, rvy = shot.uy*projectileSpeed-ownVY;
      const speed2 = rvx*rvx+rvy*rvy;
      const t = speed2 > 1e-8 ? Math.max(0,Math.min(duration,-(rx*rvx+ry*rvy)/speed2)) : 0;
      const gap = Math.hypot(rx+rvx*t,ry+rvy*t);
      clearance = Math.min(clearance,gap);
      // Ignore a warning-radius overlap that is already receding.
      if (gap < 18 && (start+t > 1e-6 || gap <= 8)) threatTime = Math.min(threatTime,start+t);
    }
  }
  const midpoint = {x:(drone.x+end.x)/2,y:(drone.y+end.y)/2};
  // Only the second-nearest live bug matters; avoid sorting for every candidate.
  let crowdClearance = Infinity;
  for (const point of [midpoint,end]) {
    let nearest = Infinity, second = Infinity;
    for (const bug of bugs) {
      if (!bug.active) continue;
      const gap = Math.hypot(bug.x-point.x,bug.y-point.y);
      if (gap < nearest) { second=nearest; nearest=gap; }
      else if (gap < second) second=gap;
    }
    crowdClearance = Math.min(crowdClearance,second);
  }
  const anchor = drone.targetPose
    ? screenPoint(drone.targetPose[0]*innerWidth,drone.targetPose[1]*innerHeight) : end;
  const score = Math.min(clearance,60)-Math.max(0,80-crowdClearance)
    -.01*Math.hypot(end.x-anchor.x,end.y-anchor.y);
  return {clearance,threatTime,score,crowdClearance};
}

function planProjectileDodge(drone,now,speed) {
  const incoming = shots.filter(shot => shot.blue);
  const holding = now < (drone.projectileHoldUntil || 0);
  if (!incoming.length && !holding) return;
  if (holding && drone.retreat && !drone.dashing && drone.targetPose) {
    const anchor = screenPoint(drone.targetPose[0]*innerWidth,drone.targetPose[1]*innerHeight);
    const gap = Math.hypot(anchor.x-drone.x,anchor.y-drone.y);
    const returning = projectilePathRisk(drone,anchor,Math.min(speed,4*gap),incoming);
    if (returning.clearance >= 28 && returning.crowdClearance >= 80) drone.retreat = null;
  }
  const goal = drone.retreat || (drone.targetPose
    ? screenPoint(drone.targetPose[0]*innerWidth,drone.targetPose[1]*innerHeight)
    : {x:drone.x,y:drone.y});
  const distance = Math.hypot(goal.x-drone.x,goal.y-drone.y);
  const plannedSpeed = drone.dashing ? 3*speed : drone.retreat ? speed : Math.min(speed,4*distance);
  const current = projectilePathRisk(drone,goal,plannedSpeed,incoming);
  if (!Number.isFinite(current.threatTime) && !(holding && current.crowdClearance < 80)) return;
  if (!drone.retreat && !holding && now < (drone.dodgeReadyAt || 0)) return;
  let best = current, bestGoal = null;
  // Stopping can avoid crossing a shot. Sixteen headings cover wall and crossfire cases.
  const candidates = [{x:drone.x,y:drone.y}];
  for (let i=0;i<16;i++) {
    const angle = i*Math.PI/8;
    candidates.push(screenPoint(drone.x+52*Math.cos(angle),drone.y+52*Math.sin(angle)));
  }
  for (const point of candidates) {
    const risk = projectilePathRisk(drone,point,speed,incoming);
    if (risk.score > best.score+1) { best=risk; bestGoal=point; }
  }
  if (!bestGoal) return;
  drone.retreat = bestGoal;
  // A safer normal-speed route may replace an unsafe rush, preserving its spent cooldown.
  drone.dashing = false;
  if (now >= (drone.dodgeReadyAt || 0)) drone.dodgeReadyAt = now+650;
  drone.projectileHoldUntil = Math.max(drone.projectileHoldUntil || 0,drone.dodgeReadyAt);
}

function blinkByRules(drone,now,speed,previous) {
  if (!drone.active || now < drone.dashReadyAt) return false;
  const incoming = shots.filter(shot => shot.blue);
  const goal = drone.retreat || (drone.targetPose
    ? screenPoint(drone.targetPose[0]*innerWidth,drone.targetPose[1]*innerHeight)
    : {x:drone.x,y:drone.y});
  const gap = Math.hypot(goal.x-drone.x,goal.y-drone.y);
  const plannedSpeed = drone.dashing ? 3*speed : drone.retreat ? speed : Math.min(speed,4*gap);
  const current = projectilePathRisk(drone,goal,plannedSpeed,incoming);
  const closeCrowd = bugs.filter(b => b.active && Math.hypot(b.x-drone.x,b.y-drone.y)<40).length >= 2;
  if (current.threatTime > .18 && !closeCrowd) return false;
  let best = current, bestGoal = null;
  for (let i=0;i<16;i++) {
    const angle = i*Math.PI/8;
    const point = screenPoint(drone.x+80*Math.cos(angle),drone.y+80*Math.sin(angle));
    const at = {...drone,x:point.x,y:point.y};
    const risk = projectilePathRisk(at,point,0,incoming);
    if (risk.clearance >= 18 && risk.crowdClearance >= 14 && risk.score > best.score+1) {
      best = risk;
      bestGoal = point;
    }
  }
  if (!bestGoal) return false;
  // Teleport the sweep origin as well, matching the game's existing blink semantics.
  const start = previous?.get(drone);
  if (start) { start.x += bestGoal.x-drone.x; start.y += bestGoal.y-drone.y; }
  drone.x = bestGoal.x;
  drone.y = bestGoal.y;
  drone.dashReadyAt = now+10000;
  drone.retreat = null;
  drone.dashing = false;
  drone.projectileHoldUntil = 0;
  return true;
}

function moveRetreat(drone,step,now) {
  if (!drone.retreat) return false;
  const dx = drone.retreat.x-drone.x, dy = drone.retreat.y-drone.y;
  const distance = Math.hypot(dx,dy);
  const fraction = distance ? Math.min(1,step*(drone.dashing ? 3 : 1)/distance) : 1;
  drone.x += dx*fraction;
  drone.y += dy*fraction;
  if (fraction === 1) {
    drone.dashing = false;
    if (now >= (drone.projectileHoldUntil || 0)) {
      drone.retreat = null;
      drone.projectileHoldUntil = 0;
    }
  }
  return true;
}
