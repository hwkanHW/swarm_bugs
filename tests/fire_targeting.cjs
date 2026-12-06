const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..');
const less=new Function(fs.readFileSync(path.join(root,'game/spatial_queries.js'),'utf8')+';return distanceLess;')();
const bugs=[];
let cached=false,selected=null;
const api=new Function('fireSafeDistance','fireDensityCone','controllerBugs','distanceLess',
  'nearest','updateFireMode','hunterPelletSpeed',
  fs.readFileSync(path.join(root,'game/pose_controller.js'),'utf8')+';return {select:selectFireTarget,aim:aimByRules};')(
    200,Math.PI/3,()=>bugs.filter(b=>b.active).map(b=>cached?{x:b.x,y:b.y,entity:b}:b),less,
    ()=>{throw Error('Old nearest-only targeting used');},(drone,now,target)=>{selected=target;},()=>460);
const drone={x:0,y:0,bearing:0,rearFire:false};
const bug=(x,y,active=true)=>({x,y,active});
function scene(...items){bugs.splice(0,bugs.length,...items);return items;}
assert.equal(api.select(drone),null);
scene(bug(50,0,false));assert.equal(api.select(drone),null);
let [near]=scene(bug(190,0),bug(-400,0),bug(-450,10),bug(-450,-10));
assert.equal(api.select(drone),near);
bugs[0].x=200;assert.equal(api.select(drone),near,'Safety boundary must be inclusive');
bugs[0].x=200.01;assert.notEqual(api.select(drone),near,'Safe distant singleton must yield to the larger crowd');
scene(bug(20,0),bug(-80,0),bug(-300,10));assert.equal(api.select(drone),bugs[0]);
// Circular wraparound: the cluster straddles -pi/pi and must remain one group.
scene(bug(230,0),bug(-400,10),bug(-400,-10),bug(-500,0));
assert.equal(api.select(drone),bugs[1]);
cached=true;assert.equal(api.select(drone),bugs[1],'Cached positions must return the actual enemy object');cached=false;
const wrapTarget=bugs[1];
api.aim(drone,100,1/60,new Map([[wrapTarget,{x:wrapTarget.x,y:wrapTarget.y-1}]]),1,0);
assert.equal(selected,wrapTarget);
assert(Math.abs(drone.bearing-Math.atan2(wrapTarget.y+12,wrapTarget.x))<1e-12);

let seed=97;const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
function bruteForce(){
  const live=bugs.filter(b=>b.active);
  let closest=null,closestDistance=Infinity;
  for(const b of live){const d=Math.hypot(b.x-drone.x,b.y-drone.y);if(d<closestDistance){closest=b;closestDistance=d;}}
  if(!closest||closestDistance<=200)return closest;
  let best=null,bestCount=-1,bestDistance=Infinity;
  for(const b of live){
    const angle=Math.atan2(b.y-drone.y,b.x-drone.x);
    const count=live.filter(other=>{
      const delta=Math.atan2(other.y-drone.y,other.x-drone.x)-angle;
      return Math.abs(Math.atan2(Math.sin(delta),Math.cos(delta)))<=Math.PI/6+1e-12;
    }).length;
    const distance=Math.hypot(b.x-drone.x,b.y-drone.y);
    if(count>bestCount||(count===bestCount&&distance<bestDistance)){best=b;bestCount=count;bestDistance=distance;}
  }
  return best;
}
for(let trial=0;trial<1000;trial++){
  drone.x=random()*1280;drone.y=random()*720;
  scene(...Array.from({length:trial%60},()=>bug(random()*1280,random()*720,random()>.15)));
  cached=Boolean(trial%2);
  assert.equal(api.select(drone),bruteForce());
}
console.log('PASS 200px danger priority, inclusive boundary, distant density targeting, circular cones, actual-target lead and 1000 brute-force comparisons.');
