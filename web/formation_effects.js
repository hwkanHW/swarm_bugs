// One lightweight drawing layer, updated by the game's existing animation loop.
(() => {
  const shared=window.wbSceneRenderer;
  const canvas = shared?.canvas ?? document.getElementById('wb-formation-links');
  const ctx = shared?.context ?? canvas?.getContext('2d');
  if (!ctx) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const links = [
    {a:0,b:1,alpha:0}, {a:1,b:2,alpha:0}, {a:2,b:0,alpha:0}
  ];
  const nodeStrength=new Float64Array(3);
  const linkStrokes=[[10,.055],[4,.14],[1.15,.62]];
  let width=0, height=0, scale=0, dirty=null;

  window.renderFormationLinks = (drones,now,dt) => {
    const ratio = Math.min(devicePixelRatio || 1,1.5);
    if (shared) { width=innerWidth; height=innerHeight; }
    else if (width !== innerWidth || height !== innerHeight || scale !== ratio) {
      width=innerWidth; height=innerHeight; scale=ratio;
      canvas.width=Math.ceil(width*scale); canvas.height=Math.ceil(height*scale);
      canvas.style.width=width+'px'; canvas.style.height=height+'px';
      ctx.setTransform(scale,0,0,scale,0,0);
      dirty=null;
    }
    if (!shared && dirty) ctx.clearRect(dirty.x,dirty.y,dirty.width,dirty.height);
    dirty=null;
    const reach = Math.min(260,Math.max(140,Math.min(width,height)*.6));
    const blend = 1-Math.exp(-Math.min(Math.max(dt || 0,0),.05)*9);
    const time = reduced.matches ? 0 : now/1000;
    nodeStrength.fill(0);
    let visible=false;
    for (const link of links) {
      const a=drones[link.a], b=drones[link.b];
      if (!a?.active || !b?.active) { link.alpha=0; continue; }
      const distance=Math.hypot(a.x-b.x,a.y-b.y);
      const proximity=Math.max(0,Math.min(1,(reach-distance)/(reach*.55)));
      const target=proximity*proximity*(3-2*proximity);
      link.alpha += (target-link.alpha)*blend;
      if (link.alpha < .008) { link.alpha=0; continue; }
      nodeStrength[link.a]=Math.max(nodeStrength[link.a],link.alpha);
      nodeStrength[link.b]=Math.max(nodeStrength[link.b],link.alpha);
      visible=true;
    }
    if (!visible) return;
    let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
    for (let i=0;i<3;i++) {
      if (!nodeStrength[i]) continue;
      minX=Math.min(minX,drones[i].x); maxX=Math.max(maxX,drones[i].x);
      minY=Math.min(minY,drones[i].y); maxY=Math.max(maxY,drones[i].y);
    }
    dirty={x:minX-32,y:minY-32,width:maxX-minX+64,height:maxY-minY+64};

    // A translucent energy sail appears only when all three links are present.
    const cohesion=Math.min(links[0].alpha,links[1].alpha,links[2].alpha);
    if (cohesion > .01) {
      const [a,b,c]=drones;
      const cx=(a.x+b.x+c.x)/3, cy=(a.y+b.y+c.y)/3;
      const pulse=.85+.15*Math.sin(time*2.4);
      const fill=ctx.createLinearGradient(a.x,a.y,c.x,c.y);
      fill.addColorStop(0,`rgba(16,185,220,${.10*cohesion*pulse})`);
      fill.addColorStop(1,`rgba(100,90,240,${.045*cohesion*pulse})`);
      ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.lineTo(c.x,c.y);
      ctx.closePath(); ctx.fillStyle=fill; ctx.fill();
      ctx.strokeStyle=`rgba(57,153,205,${.45*cohesion})`; ctx.lineWidth=1;
      ctx.beginPath();
      for (let i=0;i<6;i++) {
        const angle=i*Math.PI/3+time*.35, x=cx+9*Math.cos(angle), y=cy+9*Math.sin(angle);
        if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      }
      ctx.closePath(); ctx.stroke();
      ctx.beginPath(); ctx.arc(cx,cy,2,0,Math.PI*2);
      ctx.fillStyle=`rgba(30,168,214,${.75*cohesion})`; ctx.fill();
    }

    ctx.lineCap='round';
    for (let index=0;index<links.length;index++) {
      const link=links[index];
      if (!link.alpha) continue;
      const a=drones[link.a], b=drones[link.b], alpha=link.alpha;
      // Layered strokes give a glow without costly full-screen blur filters.
      for (const [lineWidth,opacity] of linkStrokes) {
        ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y);
        ctx.lineWidth=lineWidth; ctx.strokeStyle=`rgba(20,157,214,${opacity*alpha})`; ctx.stroke();
      }
      ctx.setLineDash([3,13]); ctx.lineDashOffset=-time*22;
      ctx.lineWidth=1; ctx.strokeStyle=`rgba(111,91,226,${.55*alpha})`;
      ctx.stroke(); ctx.setLineDash([]);
      for (let i=0;i<2;i++) {
        const t=(time*.38+i*.5+index*.19)%1;
        const x=a.x+(b.x-a.x)*t, y=a.y+(b.y-a.y)*t;
        ctx.beginPath(); ctx.arc(x,y,4,0,Math.PI*2);
        ctx.fillStyle=`rgba(41,177,227,${.18*alpha})`; ctx.fill();
        ctx.beginPath(); ctx.arc(x,y,1.6,0,Math.PI*2);
        ctx.fillStyle=`rgba(24,140,201,${.9*alpha})`; ctx.fill();
      }
    }
    for (let i=0;i<3;i++) {
      const alpha=nodeStrength[i];
      if (!alpha) continue;
      const drone=drones[i], angle=time*.7+i*Math.PI*2/3;
      ctx.lineWidth=1; ctx.strokeStyle=`rgba(22,165,209,${.55*alpha})`;
      for (let side=0;side<2;side++) {
        ctx.beginPath(); ctx.arc(drone.x,drone.y,25,angle+side*Math.PI,angle+side*Math.PI+1.9); ctx.stroke();
      }
    }
  };
})();
