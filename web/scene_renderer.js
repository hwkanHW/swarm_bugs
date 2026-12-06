// One viewport-sized buffer, cleared once and painted in explicit layer order.
(() => {
  const canvas=document.getElementById('wb-scene');
  const context=canvas?.getContext('2d');
  if (!context) return;
  for (const id of ['wb-formation-links','wb-projectiles','wb-actors']) {
    const fallback=document.getElementById(id);
    if (fallback) fallback.hidden=true;
  }
  let width=0,height=0,ratio=0;
  function clear() { context.clearRect(0,0,width,height); }
  function draw(drones,shots,now,dt) {
    const scale=Math.min(devicePixelRatio || 1,1.5);
    if (width !== innerWidth || height !== innerHeight || ratio !== scale) {
      width=innerWidth; height=innerHeight; ratio=scale;
      canvas.width=Math.ceil(width*scale); canvas.height=Math.ceil(height*scale);
      canvas.style.width=width+'px'; canvas.style.height=height+'px';
      context.setTransform(scale,0,0,scale,0,0);
    } else clear();
    context.save();
    try { window.renderFormationLinks?.(drones,now,dt); } finally { context.restore(); }
    context.save();
    try { window.renderProjectiles?.(shots); } finally { context.restore(); }
    context.save();
    try { window.wbActorRenderer?.flush(now); } finally { context.restore(); }
  }
  window.wbSceneRenderer={canvas,context,draw,clear};
})();
