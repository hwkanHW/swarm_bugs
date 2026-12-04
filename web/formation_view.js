// Sample the same team and individual actors as formation_ppo.py.
(() => {
  const label = document.getElementById('formation-mode');
  const weights = window.teamPolicyWeights;
  if (!weights) {
    label.textContent = '权重加载失败，请刷新';
    return;
  }
  function linear(input, rows, bias) {
    return rows.map((row, i) => row.reduce((sum, weight, j) => sum+weight*input[j], bias[i]));
  }
  window.wbFormation = {
    choose(obs) {
      const team = obs.slice(0,weights['hidden.weight'][0].length);
      const h = linear(team, weights['hidden.weight'], weights['hidden.bias']).map(Math.tanh);
      const logits = linear(h, weights['actor.weight'], weights['actor.bias']);
      const groupProbability = 1 / (1 + Math.exp(logits[0]-logits[1]));
      const uniform = crypto.getRandomValues(new Uint32Array(1))[0]/4294967296;
      const mode = Number(uniform < groupProbability);
      label.textContent = mode ? 'PPO · 集中' : 'PPO · 分头';
      if (!weights['local_actor.weight']) return mode;
      const moves = [mode];
      const names = [];
      for (let i=0; i<3; i++) {
        const stride = (obs.length-28)/3;
        const start = 28+i*stride;
        const local = obs.slice(start,start+stride);
        const hunter = team.length === 10
          ? [local[0], local[1], local[2], local[4] < 0 ? 1 : Math.min(1,local[4]), local[3]]
          : local.slice(0,weights['local_hidden.weight'][0].length-team.length);
        const features = team.concat(hunter);
        const h = linear(features, weights['local_hidden.weight'], weights['local_hidden.bias']).map(Math.tanh);
        const logits = linear(h, weights['local_actor.weight'], weights['local_actor.bias']);
        for (let action=3; action<logits.length; action++) {
          const target = action-3;
          if (target === i || !local[0] || !team[10+target*3]) logits[action] = -Infinity;
        }
        const exp = logits.map(v=>Math.exp(v-Math.max(...logits)));
        let draw = crypto.getRandomValues(new Uint32Array(1))[0]/4294967296 * exp.reduce((a,b)=>a+b,0);
        const move = exp.findIndex(weight => (draw -= weight) < 0);
        moves.push(move);
        const name = move >= 3 ? '支援 '+(move-2)+' 号' : ['随队','回位','向中'][move];
        names.push((i+1)+' '+(local[0] ? name : '重生中'));
      }
      document.getElementById('hunter-moves').textContent=names.join(' · ');
      return moves;
    }
  };
})();
