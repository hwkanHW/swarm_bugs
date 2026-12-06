// Compact observations for the continuous target policy, inside the game closure.
function optimizedHunterObservation(drone, index, now) {
  const abilities = formation?.observationVersion >= 3;
  if (!drone.active) return Array(abilities ? 124 : 121).fill(0);
  const vx = drone.observedVX || 0, vy = drone.observedVY || 0;
  const bugsNear = bugs.filter(b => b.active).map(b => ({dx:b.x-drone.x, dy:b.y-drone.y}))
    .sort((a,b) => a.dx*a.dx+a.dy*a.dy-b.dx*b.dx-b.dy*b.dy).slice(0,10);
  const bugFeatures = bugsNear.flatMap(b => [1,b.dx/240,b.dy/240]);
  while (bugFeatures.length < 30) bugFeatures.push(0);

  const incoming = shots.filter(shot => shot.blue).map(shot => {
    const dx = shot.x-drone.x, dy = shot.y-drone.y;
    const speed = shotSpeed(shot);
    const rvx = shot.ux*speed-vx, rvy = shot.uy*speed-vy;
    const speed2 = rvx*rvx+rvy*rvy;
    const closestTime = speed2 > 1e-8 ? -(dx*rvx+dy*rvy)/speed2 : 0;
    const time = Math.max(0,Math.min(3,closestTime));
    const miss = Math.hypot(dx+rvx*time,dy+rvy*time);
    const dangerous = miss <= 8 && closestTime >= 0 && closestTime <= 3;
    return {shot,speed,dx,dy,time,miss,dangerous};
  }).sort((a,b) => Number(b.dangerous)-Number(a.dangerous) ||
    (a.dangerous ? a.time-b.time : a.miss-b.miss) ||
    a.dx*a.dx+a.dy*a.dy-b.dx*b.dx-b.dy*b.dy).slice(0,10);
  const shotFeatures = incoming.flatMap(s => [1,s.dx/240,s.dy/240,
    s.shot.ux*s.speed/460,s.shot.uy*s.speed/460,s.time/3,s.miss/240]);
  while (shotFeatures.length < 70) shotFeatures.push(0);
  const feedback = abilities ? [Number(drone.rearFire),
    Math.min(1,Math.max(0,drone.switchReadyAt-now)/fireModeCooldown),
    Math.min(1,Math.max(0,drone.dashReadyAt-now)/10000)] : [];
  return [1,Math.min(1,Math.max(0,drone.dashReadyAt-now)/10000),
    ...quarterSamples.flatMap(sample => sample?.[index] ?? missingSectors), ...nearbySectors(drone),
    vx/250,vy/250,(drone.observedTurn || 0)/(2*Math.PI),...bugFeatures,...shotFeatures,...feedback];
}
