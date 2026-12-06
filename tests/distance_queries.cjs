const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const text=fs.readFileSync(path.join(__dirname,'../game/spatial_queries.js'),'utf8');
const api=new Function('innerWidth','innerHeight',text+`;return {less:distanceLess,second:secondNearestDistance,
  metrics:viewportMetrics,resize:(w,h)=>{innerWidth=w;innerHeight=h;},SpatialBuckets};`)(1280,720);
let seed=35;
const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
for(let i=0;i<20000;i++) {
  const x=(random()-.5)*5000,y=(random()-.5)*5000;
  const scale=1+(random()-.5)*1e-13;
  const bx=x*scale,by=y*scale;
  assert.equal(api.less(x,y,x*x+y*y,bx,by,bx*bx+by*by),Math.hypot(x,y)<Math.hypot(bx,by));
}
for(let i=0;i<1000;i++) {
  const points=Array.from({length:i%40},()=>({x:random()*1600,y:random()*1000}));
  if (i%3===0 && points.length) points.push({...points[0]});
  const x=random()*1600,y=random()*1000;
  assert.equal(api.second(x,y,points),points.map(p=>Math.hypot(p.x-x,p.y-y)).sort((a,b)=>a-b)[1]??Infinity);
}
assert.equal(api.metrics().alertRadius,Math.max(480,Math.hypot(1280,720)*.72));
api.resize(390,844);
assert.equal(api.metrics().edgeBand,Math.min(50,Math.min(390,844)*.065));
assert.equal(api.metrics().rallyRadius,Math.min(380,Math.max(190,Math.hypot(390,844)*.23)));
const index=new api.SpatialBuckets();
index.insert({},0,0);const bucket=index.cells.values().next().value;
index.clear();index.insert({},400,400);assert.equal(index.cells.values().next().value,bucket);
console.log('PASS near-tie ordering, exact second-nearest distances, cached viewport resizing and bucket reuse.');
