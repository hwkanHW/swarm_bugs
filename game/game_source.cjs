// Apply the shared observation extension to the sibling game's source.
const fs = require('node:fs');
const path = require('node:path');

function gameSource() {
  const rules = JSON.parse(fs.readFileSync(path.join(__dirname,'../game_rules.json'),'utf8'));
  if (!Number.isFinite(rules.drone_projectile_speed_per_upgrade) || rules.drone_projectile_speed_per_upgrade < 0 ||
      !Number.isFinite(rules.bug_speed_multiplier) || rules.bug_speed_multiplier <= 0) {
    throw new Error('Game rules require a nonnegative projectile upgrade bonus and a positive bug speed multiplier.');
  }
  const fireSafeDistance = rules.fire_safe_distance_px ?? 200;
  const fireDensityCone = rules.fire_density_cone_degrees ?? 60;
  if (!Number.isFinite(fireSafeDistance) || fireSafeDistance < 0 ||
      !Number.isFinite(fireDensityCone) || fireDensityCone <= 0 || fireDensityCone > 180) {
    throw new Error('Fire rules require a nonnegative safety distance and a density cone in (0,180] degrees.');
  }
  let source = fs.readFileSync(path.join(__dirname,
    '../../umi_physical_validation/scripts/tools/workbench_bug.js'), 'utf8');
  const marker = '...positions, ...spacing, ...threats, ...drones.flatMap';
  if (source.split(marker).length !== 2) {
    throw new Error('Game observation layout changed; update the heading extension.');
  }
  // Preserve the first 28 team fields, then append each sprite's body heading.
  source = source.replace(marker,
    `...positions, ...spacing, ...threats,
     ...drones.flatMap(d => d.active ? [Math.cos(d.bearing), Math.sin(d.bearing)] : [0, 0]),
     ...drones.flatMap`);
  const controller = fs.readFileSync(path.join(__dirname, 'pose_controller.js'), 'utf8');
  const observation = fs.readFileSync(path.join(__dirname, 'optimized_observation.js'), 'utf8');
  const formationObservation = fs.readFileSync(path.join(__dirname, 'formation_observation.js'), 'utf8');
  const projectileEvasion = fs.readFileSync(path.join(__dirname, 'projectile_evasion.js'), 'utf8');
  const spatialQueries = fs.readFileSync(path.join(__dirname, 'spatial_queries.js'), 'utf8');
  const patches = [
    [`  function nearest(x,y,entities=bugs) {
    let closest = null, distance = Infinity;
    for (const entity of entities) {
      const d = Math.hypot(entity.x-x,entity.y-y);
      if (entity.active && d<distance) { closest = entity; distance = d; }
    }
    return closest;
  }`,
     `  function nearest(x,y,entities=bugs) {
    let closest=null,squared=Infinity,bestDX=Infinity,bestDY=Infinity;
    for (const entity of entities) {
      if (!entity.active) continue;
      const dx=entity.x-x,dy=entity.y-y,d2=dx*dx+dy*dy;
      if (distanceLess(dx,dy,d2,bestDX,bestDY,squared)) {
        closest=entity; squared=d2; bestDX=dx; bestDY=dy;
      }
    }
    return closest;
  }`],
    ['      let best, bestScore = -Infinity;\n      // Try sideways paths when the direct route is blocked by the screen edge.',
     `      let bestX,bestY,bestScore=-Infinity;
      // Try sideways paths when the direct route is blocked by the screen edge.`],
    [`      for (const turn of [0, .8, -.8, 1.5, -1.5, 2.2, -2.2, Math.PI]) {
        const {x:px,y:py} = screenPoint(x+Math.cos(away+turn)*90,y+Math.sin(away+turn)*90);`,
     `      for (let i=0;i<8;i++) {
        const angle=away+escapeTurns[i];
        const px=bound(x+Math.cos(angle)*90,innerWidth),py=bound(y+Math.sin(angle)*90,innerHeight);`],
    ['        const stride = Math.hypot(px-x,py-y);',
     `        const sx=px-x,sy=py-y;
        if (sx*sx+sy*sy < 400-1e-9) continue;
        const stride = Math.hypot(sx,sy);`],
    ['        const score = Math.hypot(px-droneX,py-droneY) + .6*stride;',
     `        const ex=px-droneX,ey=py-droneY,remaining=bestScore-.6*stride;
        const distance2=ex*ex+ey*ey,remaining2=remaining*remaining;
        if (remaining > 0 && distance2 < remaining2-1e-12*Math.max(1,distance2,remaining2)) continue;
        const score = Math.hypot(ex,ey) + .6*stride;`],
    ['        if (score > bestScore) { best = {x:px,y:py}; bestScore = score; }',
     '        if (score > bestScore) { bestX=px; bestY=py; bestScore=score; }'],
    ['      return best;\n    }\n\n    let footholds',
     '      return bestScore === -Infinity ? undefined : {x:bestX,y:bestY};\n    }\n\n    let footholds'],
    ['    function move(now, dt, rush) {', '    function move(now, dt, rush) {\n      const metrics=viewportMetrics();'],
    ['const alertRadius = Math.max(480, Math.hypot(innerWidth,innerHeight)*.72);', 'const alertRadius = metrics.alertRadius;'],
    ['const edgeBand = Math.min(50, Math.min(innerWidth,innerHeight)*.065);', 'const edgeBand = metrics.edgeBand;'],
    ['const rallyRadius = Math.min(380, Math.max(190, Math.hypot(innerWidth,innerHeight)*.23));',
     'const rallyRadius = viewportMetrics().rallyRadius;'],
    ['    const previous = new Map();', '    const previous=previousStates; previous.clear();'],
    ['  const pelletSpeed = 460;',
     `  const pelletSpeed = 460;
  const bugSpeedMultiplier = ${rules.bug_speed_multiplier};
  const projectileSpeedPerUpgrade = ${rules.drone_projectile_speed_per_upgrade};
  const fireSafeDistance = ${fireSafeDistance};
  const fireDensityCone = ${fireDensityCone}*Math.PI/180;
  function hunterPelletSpeed(drone) {
    return pelletSpeed*(1+projectileSpeedPerUpgrade*upgradeProgress(drone.kills));
  }
  function shotSpeed(shot) { return shot.speed ?? pelletSpeed; }`],
    ['dt*(rush ? 495 : dodging ? 380 : glyph ? 770 : fleeing ? escapeSpeed : 135)',
     'dt*bugSpeedMultiplier*(rush ? 495 : dodging ? 380 : glyph ? 770 : fleeing ? escapeSpeed : 135)'],
    ['    shots.push({x,y,ux,uy,dot,blue,source,comboTile,teamLife});',
     `    const speed = blue ? pelletSpeed : hunterPelletSpeed(source);
    shots.push({x,y,ux,uy,speed,dot,blue,source,comboTile,teamLife});`],
    ['      const shot = shots[i];', '      const shot = shots[i];\n      const step = dt*shotSpeed(shot);'],
    ['Math.hypot(prey.x-drone.x,prey.y-drone.y)/pelletSpeed',
     'Math.hypot(prey.x-drone.x,prey.y-drone.y)/hunterPelletSpeed(drone)'],
    // Allow drone fire below 180 total shots, plus four enemy-only slots.
    ['  const maxShots = 64;', '  const maxShots = 184;'],
    ['    const {rotor,bearing,flashUntil} = drone;',
     '    if (window.wbActorRenderer) { window.wbActorRenderer.drone(drone); return; }\n    const {rotor,bearing,flashUntil} = drone;'],
    ['      scanLetters(performance.now());',
     `      if (window.wbActorRenderer) {
        window.wbActorRenderer.bug(canvas,x,y,heading,gait,hue,blue,performance.now());
        return;
      }
      scanLetters(performance.now());`],
    ["        canvas.style.transform = 'translate('+x+'px,'+y+'px) scale('+shrink+')';",
     `        if (window.wbActorRenderer) window.wbActorRenderer.shrink(canvas,shrink);
        else canvas.style.transform = 'translate('+x+'px,'+y+'px) scale('+shrink+')';`],
    [`    function dodge(now) {
      for (const shot of shots) {`,
     `    function dodge(now) {
      for (const candidate of nearbyFriendlyShots(x,y,reactionRange)) {
        const shot = candidate.shot ?? candidate;`],
    ['    for (const bug of bugs) {\n      if (bug.active) previous.set(bug,{x:bug.x,y:bug.y});',
     '    beginFrameQueries();\n    for (const bug of bugs) {\n      if (bug.active) previous.set(bug,{x:bug.x,y:bug.y});'],
    ['      const inFlight = shots.length;', '      prepareControllerQueries();\n      const inFlight = shots.length;'],
    ['    if (!document.hidden && !reduced.matches && !(movementOnly && !formation.headless)) frame = requestAnimationFrame(tick);',
     `    frameQueries.active=false;
    if (!formation?.headless) {
      if (window.wbSceneRenderer) window.wbSceneRenderer.draw(drones,shots,now,dt);
      else {
        window.wbActorRenderer?.flush(now);
        window.renderFormationLinks?.(drones,now,dt);
        window.renderProjectiles?.(shots);
      }
    }
    if (!document.hidden && !reduced.matches && !(movementOnly && !formation.headless)) frame = requestAnimationFrame(tick);`],
    [`    const dot = document.createElement('i');
    shotLayer.append(dot);`,
     `    const dot = formation?.headless || window.renderProjectiles ? null : document.createElement('i');
    if (dot) shotLayer.append(dot);`],
    ["    if (!blue) {\n      dot.className = \"drone-pellet\";", "    if (dot && !blue) {\n      dot.className = \"drone-pellet\";"],
    ["    dot.style.translate = x+'px '+y+'px';", "    if (dot) dot.style.translate = x+'px '+y+'px';"],
    ['        shot.dot.remove();', '        shot.dot?.remove();'],
    ["        shot.dot.style.translate = shot.x+'px '+shot.y+'px';", "        if (shot.dot) shot.dot.style.translate = shot.x+'px '+shot.y+'px';"],
    ['      shotLayer.replaceChildren();',
     '      shotLayer.replaceChildren();\n      if (window.wbSceneRenderer) window.wbSceneRenderer.clear();\n      else window.renderProjectiles?.(shots);'],
    // Decorative text footholds trigger browser layout queries; the arena uses procedural feet.
    ['  function nearbySectors(drone) {',
     '  function nearbySectors(drone) {\n    if (formation?.observationVersion >= 4) return missingSectors;'],
    [`      nextScan = now + 90;
      const found = [];`,
     `      nextScan = now + 90;
      if (formation) return;
      const found = [];`],
    // Target motion is shared by all shots in a frame; snapshot it once per side.
    [`  function advanceShots(now,dt,previous,inFlight) {
    const step = dt*pelletSpeed;`,
     `  function advanceShots(now,dt,previous,inFlight) {
    const targetGroups = [null,null];`],
    [`      for (const entity of (shot.blue ? drones : bugs)) {
        const start = previous.get(entity);
        if (!entity.active || !start) continue;
        const rx = shot.x-start.x, ry = shot.y-start.y;
        const vx = step*shot.ux-(entity.x-start.x), vy = step*shot.uy-(entity.y-start.y);`,
     `      const side = shot.blue ? 1 : 0;
      if (!targetGroups[side]) {
        targetGroups[side] = prepareCollisionTargets(side,previous);
      }
      for (const target of collisionCandidates(shot,step,targetGroups[side])) {
        const entity = target.entity;
        if (!entity.active) continue;
        const rx = shot.x-target.x, ry = shot.y-target.y;
        const vx = step*shot.ux-target.dx, vy = step*shot.uy-target.dy;`],
    // Reject obvious misses before the more expensive swept-distance calculation.
    ['        const t = v2 ? Math.max(0,Math.min(1,-(rx*vx+ry*vy)/v2)) : 0;',
     `        const radius = shot.blue ? 8 : 4;
        if (Math.min(rx,rx+vx) > radius || Math.max(rx,rx+vx) < -radius ||
            Math.min(ry,ry+vy) > radius || Math.max(ry,ry+vy) < -radius) continue;
        const t = v2 ? Math.max(0,Math.min(1,-(rx*vx+ry*vy)/v2)) : 0;`],
    ['  function evade(drone,now,step) {', '  function evade(drone,now,step,planOnly=false) {'],
    ['      const incoming = shots.find(s => {', '      const incoming = formation?.reactiveControl ? null : shots.find(s => {'],
    [
      `    if (!drone.retreat) return false;
    const dx = drone.retreat.x-drone.x, dy = drone.retreat.y-drone.y;
    const distance = Math.hypot(dx,dy);
    const fraction = distance ? Math.min(1,step*(drone.dashing ? 3 : 1)/distance) : 1;
    drone.x += dx*fraction;
    drone.y += dy*fraction;
    if (fraction===1) {
      drone.retreat=null;
      drone.dashing=false;
    }
    return true;`,
      '    return planOnly ? Boolean(drone.retreat) : moveRetreat(drone,step,now);'
    ],
    ['      } else if (formation) {',
     `      } else if (formation && formation.controlHz > 1) {
        formationEpoch ??= now;
        const control = Math.floor((now-formationEpoch+1e-6)*formation.controlHz/1000);
        if (control !== decision) {
          if (control > decision+1) quarterSamples.fill(null);
          decision = control;
          const choice = formation.headless ? formation.choose() : formation.choose(teamObservation(now));
          quarterSamples.shift();
          quarterSamples.push(drones.map(nearbySectors));
          formation.poseControl = Boolean(choice && !Array.isArray(choice) && choice.poses);
          if (!formation.poseControl) throw new Error('High-frequency control requires pose targets');
          setPoseTargets(choice.poses,now);
          formationMode = null;
        }
      } else if (formation) {`],
    ['              const nearestBugs = activeBugs.map(b => {',
     `              if (formation?.observationVersion >= 2) return optimizedHunterObservation(d,index,now);
              const nearestBugs = activeBugs.map(b => {`],
    ['...nearbySectors(d)];',
     `...nearbySectors(d), ...incomingShotObservation(d)];`],
    ['  function teamObservation(now) {',
     formationObservation + '\n' + observation + `\n  function incomingShotObservation(drone) {
    const result = [];
    if (drone.active) {
      const incoming = shots.filter(shot => shot.blue).map(shot => ({
        shot, dx:shot.x-drone.x, dy:shot.y-drone.y
      })).sort((a,b) => a.dx*a.dx+a.dy*a.dy-b.dx*b.dx-b.dy*b.dy).slice(0,10);
      for (const {shot, dx, dy} of incoming) {
        const speed = shotSpeed(shot);
        result.push(1, dx/240, dy/240, shot.ux*speed/460, shot.uy*speed/460);
      }
    }
    while (result.length < 50) result.push(0);
    return result;
  }
  function teamObservation(now) {
    if (formation?.observationVersion >= 4) return formationTeamObservation(now);`],
    ['  function tick(now) {', spatialQueries + '\n' + projectileEvasion + '\n' + controller + '\n  function tick(now) {'],
    ['const mode = Array.isArray(choice) ? choice[0] : choice;',
     `formation.poseControl = Boolean(choice && !Array.isArray(choice) && choice.poses);
          if (formation.poseControl) setPoseTargets(choice.poses,now);
          const mode = formation.poseControl ? null : Array.isArray(choice) ? choice[0] : choice;`],
    ['      } else {\n        const groupedBugs = clusteredBugs();',
     `      } else if (formation?.poseControl) {
        for (const drone of drones) if (drone.active) followPose(drone,now,dt,previous);
      } else {
        const groupedBugs = clusteredBugs();`],
    ['    drone.moveAction = 0;', '    drone.moveAction = 0;\n    drone.targetPose = null;\n    drone.targetFireMode = null;\n    drone.ruleControl = false;\n    drone.projectileHoldUntil = 0;'],
    ['previous.set(drone,{x:drone.x,y:drone.y});',
     'recordPrevious(previous,drone,true);'],
    ['previous.set(bug,{x:bug.x,y:bug.y});', 'recordPrevious(previous,bug);'],
    ['      if (!movementOnly || formation.arcade) {',
     `      for (const drone of drones) {
        const start = previous.get(drone);
        drone.observedVX = drone.active && start && dt > 0 ? (drone.x-start.x)/dt : 0;
        drone.observedVY = drone.active && start && dt > 0 ? (drone.y-start.y)/dt : 0;
        drone.observedTurn = drone.active && start && dt > 0
          ? Math.atan2(Math.sin(drone.bearing-start.bearing),Math.cos(drone.bearing-start.bearing))/dt : 0;
      }
      if (!movementOnly || formation.arcade) {`],
  ];
  for (const [before, after] of patches) {
    if (source.split(before).length !== 2) throw new Error('Game pose control hook changed: '+before);
    source = source.replace(before, after);
  }
  return source;
}

module.exports = gameSource;
if (require.main === module) process.stdout.write(gameSource());
