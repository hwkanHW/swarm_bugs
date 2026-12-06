// Batch every projectile into two canvas paths instead of updating DOM nodes.
(() => {
  const shared=window.wbSceneRenderer;
  const canvas=shared?.canvas ?? document.getElementById('wb-projectiles');
  const ctx=shared?.context ?? canvas?.getContext('2d');
  if (!ctx) return;
  let width=0,height=0,scale=0,dirty=false;
  window.renderProjectiles = shots => {
    const ratio=Math.min(devicePixelRatio || 1,1.5);
    if (!shared && (width !== innerWidth || height !== innerHeight || scale !== ratio)) {
      width=innerWidth; height=innerHeight; scale=ratio;
      canvas.width=Math.ceil(width*scale); canvas.height=Math.ceil(height*scale);
      canvas.style.width=width+'px'; canvas.style.height=height+'px';
      ctx.setTransform(scale,0,0,scale,0,0);
      dirty=false;
    }
    if (!shared && dirty) ctx.clearRect(0,0,width,height);
    dirty=shots.length > 0;
    if (!dirty) return;
    ctx.beginPath();
    for (const shot of shots) {
      if (shot.blue) continue;
      ctx.moveTo(shot.x-5.25*shot.ux,shot.y-5.25*shot.uy);
      ctx.lineTo(shot.x-.75*shot.ux,shot.y-.75*shot.uy);
    }
    ctx.strokeStyle='rgba(45,94,122,.63)'; ctx.lineWidth=1.5; ctx.lineCap='round';
    ctx.stroke();
    ctx.beginPath();
    for (const shot of shots) {
      if (!shot.blue) continue;
      ctx.moveTo(shot.x+1.5,shot.y); ctx.arc(shot.x,shot.y,1.5,0,Math.PI*2);
    }
    ctx.fillStyle='rgba(45,94,122,.63)'; ctx.fill();
  };
})();
