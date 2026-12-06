// Version 4 wire observations for the high-level, position-only formation policy.
function formationThreatSummary(drone, incoming) {
  if (!drone.active) return [1,1];
  const vx=drone.observedVX || 0, vy=drone.observedVY || 0;
  let best=null;
  for (const shot of incoming) {
    const dx=shot.x-drone.x, dy=shot.y-drone.y, speed=shotSpeed(shot);
    const rvx=shot.ux*speed-vx, rvy=shot.uy*speed-vy;
    const speed2=rvx*rvx+rvy*rvy;
    const closest=speed2 > 1e-8 ? -(dx*rvx+dy*rvy)/speed2 : 0;
    const time=Math.max(0,Math.min(3,closest));
    const miss=Math.hypot(dx+rvx*time,dy+rvy*time);
    const dangerous=miss <= 8 && closest >= 0 && closest <= 3;
    if (!best || (dangerous && !best.dangerous) || (dangerous === best.dangerous &&
        (dangerous ? time < best.time || (time === best.time && miss < best.miss) :
          miss < best.miss || (miss === best.miss && time < best.time)))) {
      best={time,miss,dangerous};
    }
  }
  return best ? [best.time/3,Math.min(1,best.miss/240)] : [1,1];
}

function formationTeamObservation(now) {
  while (teamHits.length && teamHits[0] <= now-10000) teamHits.shift();
  const grid=Array(64).fill(0);
  let liveBugs=0;
  for (const bug of bugs) {
    if (!bug.active) continue;
    const col=Math.max(0,Math.min(7,Math.floor(8*bug.x/innerWidth)));
    const row=Math.max(0,Math.min(7,Math.floor(8*bug.y/innerHeight)));
    grid[row*8+col]++;
    liveBugs++;
  }
  for (let i=0;i<grid.length;i++) grid[i] /= bugs.length;
  const states=[],abilities=[],positions=[];
  let online=0,progress=0;
  for (const drone of drones) {
    if (drone.active) {
      const level=upgradeProgress(drone.kills);
      states.push(1,drone.x/innerWidth,drone.y/innerHeight,
        (drone.observedVX || 0)/250,(drone.observedVY || 0)/250,level);
      positions.push(1,drone.x/innerWidth,drone.y/innerHeight);
      abilities.push(Number(Boolean(drone.retreat || drone.dashing)),
        Math.min(1,Math.max(0,drone.dashReadyAt-now)/10000));
      online++; progress+=level;
    } else {
      states.push(0,0,0,0,0,0); positions.push(0,0,0); abilities.push(0,0);
    }
  }
  const arena=[Math.min(innerWidth/1600,1.5),Math.min(innerHeight/1000,1.5)];
  const incoming=shots.filter(shot=>shot.blue);
  const threats=drones.flatMap(drone=>formationThreatSummary(drone,incoming));
  // The centralized policy consumes this shared state once, without identities.
  if (formation?.observationVersion >= 5) {
    return [...states,...arena,...abilities,...grid,...threats];
  }
  // The compatibility prefix supplies positions and online masks to the trainer.
  // Only the following 99-field blocks enter the network.
  const team=Array(34).fill(0);
  team[0]=online/3; team[1]=liveBugs/bugs.length; team[4]=progress/3;
  team[5]=Math.min(teamHits.length/30,1);
  team[8]=arena[0]; team[9]=arena[1];
  for (let i=0;i<positions.length;i++) team[10+i]=positions[i];
  return team.concat(...drones.map((_,index)=>[
    ...states,...[0,1,2].map(i=>Number(i===index)),...arena,...abilities,...grid,...threats
  ]));
}
