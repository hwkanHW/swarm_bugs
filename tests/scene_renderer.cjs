const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
let clears=0,depth=0;
function paint(main=false) {
  return new Proxy({clearRect(){if(main)clears++;},save(){if(main)depth++;},restore(){if(main)depth--;},
    createLinearGradient:()=>({addColorStop(){}}),createRadialGradient:()=>({addColorStop(){}})},
    {get:(target,key)=>target[key]??(()=>{})});
}
const main=paint(true),canvas={style:{},getContext:()=>main};
const nodes={'wb-scene':canvas,'wb-actor-sources':{hidden:false}};
for (const id of ['wb-actors','wb-projectiles','wb-formation-links']) nodes[id]={hidden:false,getContext(){throw Error('Extra full-screen context created');}};
const context={window:{},document:{getElementById:id=>nodes[id]},innerWidth:1280,innerHeight:720,
  devicePixelRatio:2,matchMedia:()=>({matches:false}),OffscreenCanvas:class {getContext(){return paint();}}};
for(const file of ['scene_renderer','formation_effects','projectile_renderer','actor_renderer']) {
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../web',file+'.js'),'utf8'),context);
}
const drones=[{active:true,x:400,y:300},{active:true,x:560,y:300},{active:true,x:480,y:440}];
context.window.wbActorRenderer.bug({},200,200,0,0,25,false,0);
const order=[];
for(const name of ['renderFormationLinks','renderProjectiles']){
  const original=context.window[name];context.window[name]=(...args)=>{order.push(name);return original(...args);};
}
const original=context.window.wbActorRenderer.flush;
context.window.wbActorRenderer.flush=(...args)=>{order.push('actors');return original(...args);};
const scene=context.window.wbSceneRenderer;
scene.draw(drones,[{x:100,y:100,ux:1,uy:0,blue:false}],0,1/60);
assert.equal(clears,0); // Initial resize clears the bitmap implicitly.
assert.deepEqual(order,['renderFormationLinks','renderProjectiles','actors']);
scene.draw(drones,[],17,1/60);assert.equal(clears,1);assert.equal(depth,0);
assert.equal(canvas.width,1920);assert.equal(canvas.height,1080);
for(const id of ['wb-actors','wb-projectiles','wb-formation-links','wb-actor-sources']) assert(nodes[id].hidden);
context.innerWidth=390;context.innerHeight=844;scene.draw(drones,[],33,1/60);
assert.equal(canvas.width,585);assert.equal(canvas.height,1266);assert.equal(depth,0);
scene.clear();assert.equal(clears,2);
const fallback={window:{},document:{getElementById:()=>({getContext:()=>null})}};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../web/scene_renderer.js'),'utf8'),fallback);
assert.equal(fallback.window.wbSceneRenderer,undefined);
console.log('PASS one viewport context, layer ordering, one clear per frame, state isolation, resize and legacy fallback.');
