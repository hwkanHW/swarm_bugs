const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..');
const original=fs.readFileSync(path.join(root,'../umi_physical_validation/scripts/tools/workbench_bug.js'),'utf8');
const current=require(path.join(root,'game/game_source.cjs'))();
function search(source) {
  const start=source.indexOf('    function escapeTarget(droneX,droneY) {');
  const end=source.indexOf('    let footholds',start);
  let calls=0;
  const math=Object.create(Math);math.hypot=(...args)=>{calls++;return Math.hypot(...args);};
  const api=new Function('Math',`let x=0,y=0,innerWidth=1280,innerHeight=720;
    const escapeTurns=[0,.8,-.8,1.5,-1.5,2.2,-2.2,Math.PI];
    function bound(n,extent){return Math.max(10,Math.min(extent-10,n));}
    function screenPoint(px,py){return{x:bound(px,innerWidth),y:bound(py,innerHeight)};}
    ${source.slice(start,end)}
    return (px,py,tx,ty,w,h)=>{x=px;y=py;innerWidth=w;innerHeight=h;return escapeTarget(tx,ty);};`)(math);
  return {run:api,calls:()=>calls};
}
const a=search(original),b=search(current);
let seed=15;const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
for(let i=0;i<20000;i++) {
  const [w,h]=i%2?[390,844]:[1280,720];
  const x=i%5===0?10:10+random()*(w-20),y=i%7===0?h-10:10+random()*(h-20);
  const tx=random()*w,ty=random()*h;
  assert.deepEqual(b.run(x,y,tx,ty,w,h),a.run(x,y,tx,ty,w,h));
}
for(const x of [10,128,640,1270])for(const y of [10,128,360,710]){
  assert.deepEqual(b.run(x,y,x,y,1280,720),a.run(x,y,x,y,1280,720));
}
assert(b.calls()<a.calls());
console.log(`PASS 20016 exact escape targets including walls and overlaps; hypot calls ${a.calls()} -> ${b.calls()}.`);
