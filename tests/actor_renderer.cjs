const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const source=fs.readFileSync(path.join(__dirname,'../web/actor_renderer.js'),'utf8');
let images=0,blits=0,gradients=0;
const gradient=()=>{gradients++;return {addColorStop(){}};};
const paint=new Proxy({createLinearGradient:gradient,
  createRadialGradient:gradient,drawImage(){blits++;}},
  {get:(target,key)=>target[key]??(()=>{})});
const canvas={style:{},getContext:()=>paint},sources={hidden:false};
const context={window:{},document:{getElementById:id=>id==='wb-actors'?canvas:sources},
  matchMedia:()=>({matches:false}),innerWidth:1280,innerHeight:720,devicePixelRatio:2,
  OffscreenCanvas:class {constructor(){images++;}getContext(){return paint;}}};
vm.runInNewContext(source,context);
const render=context.window.wbActorRenderer,node={};
assert.equal(sources.hidden,true);
render.bug(node,100,100,0,0,25,false,0);
render.flush(0);assert.equal(images,1);assert.equal(blits,1);
for(let i=0;i<100;i++)render.flush(i);
assert.equal(images,1,'An unchanged body frame should reuse its cached texture');
assert.equal(gradients,2,'Cached bodies should not recreate gradients');
for(let i=0;i<200;i++){
  render.bug(node,100,100,0,i*.1,25,false,0);render.flush(i);
}
assert.equal(images,1,'All body frames should share one atlas');
assert(gradients<=48,'Body animation cache exceeded its 24 phase slots');
render.shrink(node,0);const previous=blits;render.flush(1000);assert.equal(blits,previous);
const drone={canvas:{},x:100,y:200,bearing:0,kills:20,rearFire:false,flashUntil:0,active:true};
const before=JSON.stringify(drone);render.drone(drone);render.flush(1000);
assert.equal(JSON.stringify(drone),before,'Rendering mutated the game state');
drone.active=false;render.flush(1100);render.flush(1400);drone.active=true;render.drone(drone);render.flush(1500);
context.innerWidth=390;context.innerHeight=844;render.flush(1600);
assert.equal(canvas.width,585);assert.equal(canvas.height,1266);
assert.equal(canvas.style.width,'390px');assert.equal(canvas.style.height,'844px');
const fallback={window:{},document:{getElementById:()=>({getContext:()=>null})}};
vm.runInNewContext(source,fallback);assert.equal(fallback.window.wbActorRenderer,undefined);
console.log('PASS lazy animation reuse, bounded phase cache, shrinking, death/respawn, no state mutation, resize, DPR cap and canvas fallback.');
