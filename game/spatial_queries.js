// Conservative broad-phase queries. Candidate order matches the original arrays.
class SpatialBuckets {
  constructor(size=128) { this.size=size; this.cells=new Map(); this.items=[]; this.stamp=0; this.pool=[]; }
  clear() {
    for (const cell of this.cells.values()) { cell.length=0; this.pool.push(cell); }
    this.cells.clear(); this.items.length=0;
  }
  insert(item,minX,minY,maxX=minX,maxY=minY) {
    item.order=this.items.length; item.queryStamp=0; this.items.push(item);
    const left=Math.floor(minX/this.size), right=Math.floor(maxX/this.size);
    const top=Math.floor(minY/this.size), bottom=Math.floor(maxY/this.size);
    for (let y=top;y<=bottom;y++) for (let x=left;x<=right;x++) {
      const key=y*65536+x;
      let cell=this.cells.get(key);
      if (!cell) { cell=this.pool.pop() || []; this.cells.set(key,cell); }
      cell.push(item);
    }
  }
  query(minX,minY,maxX,maxY,out) {
    out.length=0;
    const left=Math.floor(minX/this.size), right=Math.floor(maxX/this.size);
    const top=Math.floor(minY/this.size), bottom=Math.floor(maxY/this.size);
    // Long/high-speed sweeps fall back to a bounded scan of all indexed items.
    if ((right-left+1)*(bottom-top+1) > Math.max(16,this.cells.size*2)) return this.items;
    const stamp=++this.stamp;
    for (let y=top;y<=bottom;y++) for (let x=left;x<=right;x++) {
      const cell=this.cells.get(y*65536+x);
      if (!cell) continue;
      for (const item of cell) if (item.queryStamp !== stamp) {
        item.queryStamp=stamp; out.push(item);
      }
    }
    out.sort((a,b)=>a.order-b.order);
    return out;
  }
}

const friendlyShotIndex=new SpatialBuckets();
const collisionIndex=new SpatialBuckets();
const nearbyShotBuffer=[],collisionBuffer=[];
const friendlyShotPool=[],liveBugPool=[],incomingPool=[];
const targetPools=[[],[]],targetLists=[[],[]];
const frameQueries={active:false,ready:false,incoming:[],liveBugs:[]};
const previousStates=new Map(),previousPool=new WeakMap();
const escapeTurns=[0,.8,-.8,1.5,-1.5,2.2,-2.2,Math.PI];
const dodgeDirections=Array.from({length:16},(_,i)=>[Math.cos(i*Math.PI/8),Math.sin(i*Math.PI/8)]);
const dimensions={width:NaN,height:NaN};
function viewportMetrics() {
  if (dimensions.width !== innerWidth || dimensions.height !== innerHeight) {
    dimensions.width=innerWidth; dimensions.height=innerHeight;
    dimensions.diagonal=Math.hypot(innerWidth,innerHeight);
    dimensions.alertRadius=Math.max(480,dimensions.diagonal*.72);
    dimensions.edgeBand=Math.min(50,Math.min(innerWidth,innerHeight)*.065);
    dimensions.rallyRadius=Math.min(380,Math.max(190,dimensions.diagonal*.23));
  }
  return dimensions;
}
// Squared comparisons handle the common case; near ties retain hypot's ordering.
function distanceLess(dx,dy,squared,bestDX,bestDY,bestSquared) {
  if (bestSquared === Infinity) return true;
  const margin=1e-12*Math.max(1,squared,bestSquared);
  if (squared < bestSquared-margin) return true;
  if (squared > bestSquared+margin) return false;
  return Math.hypot(dx,dy) < Math.hypot(bestDX,bestDY);
}
function secondNearestDistance(x,y,points) {
  let first=Infinity,second=Infinity,firstX=Infinity,firstY=Infinity,secondX=Infinity,secondY=Infinity;
  for (const point of points) {
    const dx=point.x-x,dy=point.y-y,squared=dx*dx+dy*dy;
    if (distanceLess(dx,dy,squared,firstX,firstY,first)) {
      second=first; secondX=firstX; secondY=firstY;
      first=squared; firstX=dx; firstY=dy;
    } else if (distanceLess(dx,dy,squared,secondX,secondY,second)) {
      second=squared; secondX=dx; secondY=dy;
    }
  }
  return Math.hypot(secondX,secondY);
}
function recordPrevious(previous,entity,heading=false) {
  let state=previousPool.get(entity);
  if (!state) { state={}; previousPool.set(entity,state); }
  state.x=entity.x; state.y=entity.y;
  if (heading) state.bearing=entity.bearing;
  previous.set(entity,state);
}
function beginFrameQueries() {
  frameQueries.active=true; frameQueries.ready=false;
  friendlyShotIndex.clear();
  let count=0;
  for (const shot of shots) if (!shot.blue) {
    const item=friendlyShotPool[count] || (friendlyShotPool[count]={});
    item.shot=shot; count++;
    friendlyShotIndex.insert(item,shot.x,shot.y);
  }
}
function nearbyFriendlyShots(x,y,range) {
  if (!frameQueries.active) return shots;
  const radius=range+11;
  return friendlyShotIndex.query(x-radius,y-radius,x+radius,y+radius,nearbyShotBuffer);
}
function prepareControllerQueries() {
  const live=frameQueries.liveBugs,incoming=frameQueries.incoming;
  live.length=0; incoming.length=0;
  for (const bug of bugs) if (bug.active) {
    const item=liveBugPool[live.length] || (liveBugPool[live.length]={});
    item.entity=bug; item.x=bug.x; item.y=bug.y; live.push(item);
  }
  for (const shot of shots) if (shot.blue) {
    const item=incomingPool[incoming.length] || (incomingPool[incoming.length]={});
    const speed=shotSpeed(shot);
    item.x=shot.x; item.y=shot.y; item.ux=shot.ux; item.uy=shot.uy; item.speed=speed;
    item.vx=shot.ux*speed; item.vy=shot.uy*speed; incoming.push(item);
  }
  frameQueries.ready=true;
}
function controllerBugs() {
  return frameQueries.active && frameQueries.ready ? frameQueries.liveBugs : bugs.filter(b=>b.active);
}
function controllerIncoming() {
  return frameQueries.active && frameQueries.ready ? frameQueries.incoming : shots.filter(s=>s.blue);
}
function prepareCollisionTargets(side,previous) {
  const list=targetLists[side],pool=targetPools[side];
  list.length=0;
  for (const entity of (side ? drones : bugs)) {
    const start=previous.get(entity);
    if (!entity.active || !start) continue;
    const item=pool[list.length] || (pool[list.length]={});
    item.entity=entity; item.x=start.x; item.y=start.y;
    item.dx=entity.x-start.x; item.dy=entity.y-start.y; list.push(item);
  }
  if (!side) indexCollisionTargets(list);
  return list;
}
function indexCollisionTargets(targets) {
  collisionIndex.clear();
  for (const target of targets) {
    const radius=4+1e-6;
    collisionIndex.insert(target,Math.min(target.x,target.x+target.dx)-radius,
      Math.min(target.y,target.y+target.dy)-radius,Math.max(target.x,target.x+target.dx)+radius,
      Math.max(target.y,target.y+target.dy)+radius);
  }
}
function collisionCandidates(shot,step,targets) {
  if (shot.blue) return targets;
  const endX=shot.x+step*shot.ux,endY=shot.y+step*shot.uy;
  return collisionIndex.query(Math.min(shot.x,endX),Math.min(shot.y,endY),
    Math.max(shot.x,endX),Math.max(shot.y,endY),collisionBuffer);
}
