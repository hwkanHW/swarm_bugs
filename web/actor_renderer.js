// All characters share one canvas. Body animation textures are cached lazily.
(() => {
  const shared=window.wbSceneRenderer;
  const canvas=shared?.canvas ?? document.getElementById('wb-actors');
  const ctx=shared?.context ?? canvas?.getContext('2d');
  if (!ctx) return;
  const sources=document.getElementById('wb-actor-sources');
  if (sources) sources.hidden=true;
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const records=new WeakMap(),bugs=[],drones=[],styles=new Map();
  const tau=Math.PI*2,frameCount=24;
  let width=0,height=0,ratio=0,dirty=false;

  function bodyFrame(hue,blue,phase) {
    const key=blue ? 'amoeba' : hue;
    let frames=styles.get(key);
    if (!frames) {
      // Bound texture storage if a page creates additional color variants.
      if (styles.size >= 64) styles.delete(styles.keys().next().value);
      const image=typeof OffscreenCanvas === 'function' ? new OffscreenCanvas(48*frameCount,48) : document.createElement('canvas');
      image.width=48*frameCount; image.height=48;
      frames={image,paint:image.getContext('2d'),ready:new Uint8Array(frameCount),index:0};
      styles.set(key,frames);
    }
    const index=Math.floor(((phase%tau+tau)%tau)/tau*frameCount);
    frames.index=index;
    if (frames.ready[index]) return frames;
    const paint=frames.paint,p=index*tau/frameCount;
    const wave=Math.sin(p),stretch=1+.13*wave,bend=2.4*Math.sin(p*.83);
    paint.save(); paint.translate(index*48+24,24); paint.scale(stretch,1/stretch); paint.beginPath();
    if (blue) {
      for (let n=0;n<64;n++) {
        const angle=n*Math.PI/32;
        const radius=12+2.6*Math.sin(3*angle+p)+1.6*Math.cos(5*angle-p*.65);
        const x=radius*Math.cos(angle),y=.88*radius*Math.sin(angle);
        if (n===0) paint.moveTo(x,y); else paint.lineTo(x,y);
      }
    } else {
      paint.moveTo(-15,bend);
      paint.bezierCurveTo(-15,-7+bend,-6,-10,3,-7);
      paint.bezierCurveTo(10,-6-wave,16,-5,15,1-bend*.45);
      paint.bezierCurveTo(14,7-bend,8,9,1,7+wave);
      paint.bezierCurveTo(-6,5,-14,9+bend,-15,bend);
    }
    paint.closePath();
    const membrane=blue ? paint.createRadialGradient(-4,-5,1,0,0,15) : paint.createLinearGradient(-14,-6,14,7);
    for (let i=0;i<=4;i++) membrane.addColorStop(i/4,
      blue ? `hsl(${192+i*7},90%,${86-i*12}%)` : `hsla(${hue+i*56},85%,64%,.88)`);
    paint.fillStyle=membrane; paint.fill();
    paint.strokeStyle=blue ? '#235ba4' : `hsla(${hue+120},48%,36%,.55)`;
    paint.lineWidth=.85; paint.lineCap='round'; paint.stroke(); paint.clip();
    const shading=paint.createRadialGradient(-5,-3+wave,1,-2,0,15);
    shading.addColorStop(0,'rgba(255,255,255,.65)');
    shading.addColorStop(.53,'rgba(255,255,255,.03)');
    shading.addColorStop(1,'rgba(34,22,89,.38)');
    paint.fillStyle=shading; paint.fillRect(-18,-12,36,24);
    for (const [x,y,rx,ry] of [[2,1,3.4,2.1],[-8,2,1.4,1.2],[9,-1,1.6,1.3]]) {
      paint.beginPath(); paint.ellipse(x+wave*.8,y,rx,ry,-.3,0,tau);
      paint.fillStyle=blue ? '#234599aa' : `hsla(${hue+115},70%,44%,.44)`; paint.fill();
    }
    paint.beginPath(); paint.ellipse(-5,-4+wave*.7,4.4,1.2,-.15,0,tau);
    paint.fillStyle='rgba(255,255,255,.85)'; paint.fill();
    paint.restore(); frames.ready[index]=1;
    return frames;
  }

  function paintBug(bug) {
    if (bug.scale <= 0) return;
    const size=(bug.blue ? 26 : 21)/48*bug.scale;
    ctx.save(); ctx.translate(bug.x,bug.y); ctx.rotate(bug.heading); ctx.scale(size,size);
    ctx.strokeStyle=`hsla(${bug.hue},65%,44%,.45)`; ctx.lineWidth=.85; ctx.lineCap='round';
    ctx.beginPath();
    for (const side of [-1,1]) for (let i=0;i<3;i++) {
      const hip=(i-1)*6;
      const stride=Math.sin(bug.gait+i*Math.PI+(side===1 ? Math.PI : 0));
      const toeX=hip+stride*2+(i-1)*2,toeY=side*(8+stride);
      ctx.moveTo(hip,side*3); ctx.lineTo((hip+toeX)/2+stride*3,toeY*.55+side*2); ctx.lineTo(toeX,toeY);
    }
    ctx.stroke();
    const phase=reduced.matches ? 0 : bug.gait+bug.now*.0025;
    const frame=bodyFrame(bug.hue,bug.blue,phase);
    ctx.drawImage(frame.image,frame.index*48,0,48,48,-24,-24,48,48);
    ctx.restore();
  }

  function paintDrone(drone,now) {
    const live=drone.source.active;
    if (live) drone.downAt=null;
    else if (drone.downAt === null) drone.downAt=now;
    const alpha=live ? 1 : Math.max(0,1-(now-drone.downAt)/220);
    if (!alpha) return;
    ctx.save(); ctx.globalAlpha=alpha;
    ctx.translate(drone.x,drone.y); ctx.rotate(drone.bearing); ctx.scale(38/80,38/80);
    const hue=215+145*Math.min(drone.kills/20,1);
    ctx.strokeStyle=`hsl(${hue},42%,40%)`; ctx.lineWidth=3;
    ctx.beginPath(); ctx.moveTo(-15,-14); ctx.lineTo(15,14); ctx.moveTo(-15,14); ctx.lineTo(15,-14); ctx.stroke();
    ctx.fillStyle=`hsl(${hue},45%,51%)`;
    for (const x of [-15,15]) for (const y of [-14,14]) {
      ctx.beginPath(); ctx.ellipse(x,y,9,2.5,reduced.matches ? .5 : now*.018*Math.sign(x*y),0,tau); ctx.fill();
    }
    ctx.fillStyle=`hsl(${hue},64%,52%)`;
    ctx.beginPath(); ctx.roundRect(-13,-7,26,14,7); ctx.fill();
    ctx.fillStyle=now < drone.flashUntil ? '#fff7cc' : '#ffe2dc';
    ctx.beginPath(); ctx.arc(drone.rearFire ? -8 : 8,0,2,0,tau); ctx.fill(); ctx.restore();
  }

  window.wbActorRenderer={
    bug(node,x,y,heading,gait,hue,blue,now) {
      let bug=records.get(node);
      if (!bug) { bug={}; records.set(node,bug); bugs.push(bug); }
      bug.x=x; bug.y=y; bug.heading=heading; bug.gait=gait;
      bug.hue=hue; bug.blue=blue; bug.now=now; bug.scale=1;
    },
    shrink(node,scale) { const bug=records.get(node); if (bug) bug.scale=scale; },
    drone(source) {
      let drone=records.get(source.canvas);
      if (!drone) { drone={source,downAt:null}; records.set(source.canvas,drone); drones.push(drone); }
      drone.x=source.x; drone.y=source.y; drone.bearing=source.bearing;
      drone.kills=source.kills; drone.rearFire=source.rearFire; drone.flashUntil=source.flashUntil;
    },
    flush(now) {
      const scale=Math.min(devicePixelRatio || 1,1.5);
      if (!shared && (width !== innerWidth || height !== innerHeight || ratio !== scale)) {
        width=innerWidth; height=innerHeight; ratio=scale;
        canvas.width=Math.ceil(width*scale); canvas.height=Math.ceil(height*scale);
        canvas.style.width=width+'px'; canvas.style.height=height+'px';
        ctx.setTransform(scale,0,0,scale,0,0); dirty=false;
      }
      if (!shared && dirty) ctx.clearRect(0,0,width,height);
      dirty=bugs.length > 0 || drones.length > 0;
      for (const bug of bugs) paintBug(bug);
      for (const drone of drones) paintDrone(drone,now);
    }
  };
})();
