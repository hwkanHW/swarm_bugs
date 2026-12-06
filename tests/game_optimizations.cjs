// Run with: node tests/game_optimizations.cjs
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
const noop=()=>{};
const SpatialBuckets=new Function(fs.readFileSync(path.join(root,'game/spatial_queries.js'),'utf8')+
  ';return SpatialBuckets;')();
let randomSeed=91;
const random=()=>((randomSeed=(Math.imul(randomSeed,1664525)+1013904223)>>>0)/4294967296);
const index=new SpatialBuckets(),buffer=[];
const boxes=Array.from({length:1000},(_,id)=>{
  const x=random()*2000-200,y=random()*1200-200;
  return {id,x,y,right:x+random()*150,bottom:y+random()*150};
});
for (const box of boxes) index.insert(box,box.x,box.y,box.right,box.bottom);
for (let i=0;i<1000;i++) {
  const x=random()*2000-200,y=random()*1200-200,right=x+random()*200,bottom=y+random()*200;
  const actual=index.query(x,y,right,bottom,buffer),ids=actual.map(item=>item.id);
  assert.deepEqual(ids,[...new Set(ids)].sort((a,b)=>a-b));
  for (const box of boxes) if (box.x <= right && box.right >= x && box.y <= bottom && box.bottom >= y) {
    assert(ids.includes(box.id),'Spatial query omitted an overlapping object');
  }
}
assert.equal(index.query(-1e9,-1e9,1e9,1e9,buffer).length,boxes.length);
index.clear(); assert.equal(index.query(0,0,100,100,buffer).length,0);

const source=require(path.join(root,'game/game_source.cjs'))();
// Brute-force reference keeps the exact narrow-phase rules but scans every item.
const reference=source
  .replace('if (shot.blue) return targets;','return targets;')
  .replace('if (!frameQueries.active) return shots;','return shots;')
  .replace('return frameQueries.active && frameQueries.ready ? frameQueries.liveBugs : bugs.filter(b=>b.active);',
    'return bugs.filter(b=>b.active);')
  .replace('return frameQueries.active && frameQueries.ready ? frameQueries.incoming : shots.filter(s=>s.blue);',
    'return shots.filter(s=>s.blue);')
  .replace(/function distanceLess\([^]*?\n\}/,
    'function distanceLess(dx,dy,squared,bestDX,bestDY,bestSquared) { return Math.hypot(dx,dy)<Math.hypot(bestDX,bestDY);\n}')
  .replace(/function secondNearestDistance\([^]*?\n\}/,
    'function secondNearestDistance(x,y,points) { return points.map(p=>Math.hypot(p.x-x,p.y-y)).sort((a,b)=>a-b)[1] ?? Infinity;\n}');
assert.notEqual(reference,source);

function game(text,initialSeed,width,height,hz,mode) {
  let time=0,callback,seed=initialSeed,kills=0,deaths=0,combos=0;
  const math=Object.create(Math);
  math.random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  function canvas(blue=false) {
    const classes=new Set(blue ? ['wb-amoeba'] : []);
    return {style:{},getContext:()=>({scale:noop}),classList:{contains:x=>classes.has(x),
      add:x=>classes.add(x),remove:x=>classes.delete(x)}};
  }
  const fleet=Array.from({length:3},()=>canvas());
  const bugs=Array.from({length:50},(_,i)=>canvas(i===49));
  const formation={headless:true,controlHz:hz,reactiveControl:true,observationVersion:4,
    choose:()=>mode==='legacy' ? 0 : {poses:[[.2,.7],[.5,.2],[.8,.7]]}};
  const board={dispatchEvent(e){
    if (e.type==='wb-bug-caught') { kills++; if (e.detail?.combo) combos++; }
    if (e.type==='wb-drone-down') deaths++;
  }};
  const doc={addEventListener:noop,querySelectorAll:s=>s==='.wb-drone'?fleet:bugs,
    getElementById:id=>id==='wb-team-score'?board:{append:noop,replaceChildren:noop},
    createElement:()=>({style:{},remove:noop})};
  text=text.replace('  if (formation) formation.observe =',
    '  if (formation) formation.test={drones,bugs,shots,pellet,advanceShots};\n  if (formation) formation.observe =');
  new Function('window','document','performance','Math','requestAnimationFrame','cancelAnimationFrame',
    'matchMedia','innerWidth','innerHeight','devicePixelRatio',text)(
      {wbFormation:formation,addEventListener:noop},doc,{now:()=>time},math,
      f=>{callback=f;return 1;},noop,()=>({matches:false,addEventListener:noop}),width,height,1);
  return {
    step(frame){time=frame*1000/60;callback(time);},
    snapshot:()=>({kills,deaths,combos,seed,obs:formation.observe(),
      shots:formation.test.shots.map(s=>[s.x,s.y,s.ux,s.uy,s.speed]),
      bugs:formation.test.bugs.map(b=>[b.x,b.y,b.active])}),
    api:formation.test
  };
}

for (const [seed,width,height,hz,mode] of [
  [7,1280,720,1,'pose'],[8,390,844,5,'pose'],[9,1440,900,1,'legacy']
]) {
  const a=game(reference,seed,width,height,hz,mode),b=game(source,seed,width,height,hz,mode);
  for (let frame=1;frame<=1200;frame++) {
    a.step(frame);b.step(frame);
    if (frame%10===0) assert.deepEqual(a.snapshot(),b.snapshot());
  }
}

// High-speed shots and moving targets cross many cells, including exact cell boundaries.
for (let trial=0;trial<300;trial++) {
  const fixture=Array.from({length:50},()=>({x:random()*1280,y:random()*720,
    dx:(random()-.5)*350,dy:(random()-.5)*350}));
  const shots=Array.from({length:184},()=>{
    const angle=random()*Math.PI*2;
    return {x:random()*1280,y:random()*720,ux:Math.cos(angle),uy:Math.sin(angle),
      speed:100+random()*15000,blue:random()<.15,comboTile:-1};
  });
  if (trial===0) {
    fixture[0]={x:128,y:128,dx:0,dy:0};
    shots[0]={x:100,y:132,ux:1,uy:0,speed:1000,blue:false,comboTile:-1};
  }
  function sweep(text) {
    const g=game(text,7,1280,720,1,'pose'),api=g.api,previous=new Map();
    const targets=fixture.map(t=>({active:true,x:t.x+t.dx,y:t.y+t.dy,catchAt(){this.active=false;}}));
    // Override bug getters with deterministic moving point targets.
    api.bugs.splice(0,api.bugs.length,...targets);
    targets.forEach((target,i)=>previous.set(target,{x:fixture[i].x,y:fixture[i].y}));
    api.shots.push(...shots.map(s=>({...s,dot:null})));
    api.advanceShots(0,.05,previous,api.shots.length);
    return {active:targets.map(t=>t.active),shots:api.shots.map(s=>[s.x,s.y,s.blue])};
  }
  assert.deepEqual(sweep(reference),sweep(source));
}
console.log('PASS conservative spatial queries, stable ordering, high-speed sweeps and exact game parity across desktop/mobile, 1/5 Hz and legacy controls.');
