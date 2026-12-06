// Headless adapter for the original game's animation loop; gameplay stays in workbench_bug.js.
const readline = require('node:readline');
const source = require('./game_source.cjs')();
const runGame = new Function('window','document','performance','Math','requestAnimationFrame',
  'cancelAnimationFrame','matchMedia','innerWidth','innerHeight','devicePixelRatio',source);
const bugCount = Number(process.argv[2] ?? 19);
const observationVersion = process.argv[3] === 'central' ? 5 : process.argv[3] === 'formation' ? 4 : process.argv[3] === 'abilities' ? 3 : process.argv[3] === 'optimized' ? 2 : 1;
const controlHz = Number(process.argv[4] ?? 1);
const reactiveControl = process.argv[5] === 'reactive';
if (!Number.isInteger(controlHz) || controlHz < 1 || 60 % controlHz !== 0) {
  throw new Error('controlHz must be a positive integer divisor of 60');
}
const noop = ()=>{};
function game(seed) {
  let time=0, frames=0, score=0, combos=0, callback, action=null;
  const lostUpgrades=[0,0,0];
  const formation={headless:true, observationVersion, controlHz, reactiveControl, choose:()=>action,
    onHunterDown(index, progress) { lostUpgrades[index] += progress; }};
  const math=Object.create(Math);
  math.random=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);
  const deaths=[0,0,0];
  function canvas(blue=false) {
    const classes=new Set(blue ? ['wb-amoeba'] : []);
    return {style:{}, getContext:()=>({scale:noop}),
            classList:{contains:name=>classes.has(name),add:name=>classes.add(name),
                       remove:name=>classes.delete(name)}};
  }
  const bugs=Array.from({length:bugCount},(_,i)=>canvas(i===bugCount-1));
  const fleet=Array.from({length:3},()=>canvas());
  const shots={append:noop,replaceChildren:noop};
  const board={dispatchEvent(event) {
    if (event.type==='wb-bug-caught') {
      score++;
      if (event.detail?.combo) combos++;
    }
    if (event.type==='wb-drone-down') deaths[event.detail]++;
  }};
  const doc={addEventListener:noop,querySelectorAll:s=>s==='.wb-drone'?fleet:bugs,
             getElementById:id=>id==='wb-team-score'?board:shots,
             createElement:()=>({style:{},remove:noop})};
  const screens=[[1280,720],[1440,900],[960,720],[390,844]];
  const [w,h]=screens[seed%4];
  runGame({wbFormation:formation,addEventListener:noop},doc,{now:()=>time},math,
          f=>{callback=f;return 1;},noop,()=>({matches:false,addEventListener:noop}),w,h,1);
  return {
    observe:()=>formation.observe(),
    step(mode) {
      action=mode;
      lostUpgrades.fill(0);
      const before=score, previous=deaths.slice(), previousCombos=combos;
      let offlineFrames=0;
      for(let i=0;i<60/controlHz;i++){
        if (fleet.filter(d=>d.classList.contains('is-down')).length>=2) offlineFrames++;
        time=++frames*1000/60;
        callback(time);
      }
      return [score-before,...deaths.map((n,i)=>n-previous[i]),offlineFrames/60,
              combos-previousCombos,...lostUpgrades];
    }
  };
}
let games=[];
readline.createInterface({input:process.stdin}).on('line',line=>{
  const req=JSON.parse(line);
  let rewards=[];
  if(req.seeds) games=req.seeds.map(game);
  else rewards=games.map((g,i)=>g.step(req.actions[i]));
  process.stdout.write(JSON.stringify({obs:games.map(g=>g.observe()),rewards})+'\n');
});
