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
  const observationTeamSize = 34;
  const localInputs = weights['local_hidden.weight']
    ? weights['local_hidden.weight'][0].length - (weights['hidden.weight']?.[0].length ?? 34)
    : 0;
  if (weights['pose_actor.weight']) {
    function normal() {
      const draw = crypto.getRandomValues(new Uint32Array(2));
      const u = (draw[0]+.5)/4294967296;
      const v = (draw[1]+.5)/4294967296;
      return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);
    }
    function binary(logit) {
      const draw = crypto.getRandomValues(new Uint32Array(1))[0]/4294967296;
      return Number(draw < 1/(1+Math.exp(-logit)));
    }
    window.wbFormation = {
      observationVersion: weights.observation_version >= 4 ? 3 : Math.min(weights.observation_version ?? 1, 2),
      controlHz: weights.control_hz ?? 1,
      reactiveControl: Boolean(weights.reactive_control ?? 0),
      choose(obs) {
        const team = obs.slice(0,34);
        const targets = [], names = [];
        const stride = (obs.length-observationTeamSize)/3;
        label.textContent = weights.reactive_control ? 'PPO · 编队 / 逐帧避险' : 'PPO · 目标位置与朝向';
        for (let i=0; i<3; i++) {
          const start = observationTeamSize+i*stride;
          const local = obs.slice(start,start+stride);
          let features = team.concat(local.slice(0,localInputs));
          if (weights.observation_version >= 3) {
            const all = team.concat(local.slice(0,121),team.slice(11+i*3,13+i*3),local.slice(121));
            features = weights.input_indices.map(j => all[j]);
          }
          const h = linear(features,weights['local_hidden.weight'],weights['local_hidden.bias']).map(Math.tanh);
          const mean = linear(h,weights['pose_actor.weight'],weights['pose_actor.bias']);
          const action = mean.slice(0,weights.pose_log_std.length)
            .map((m,j) => m+Math.exp(Math.max(-3,Math.min(1,weights.pose_log_std[j])))*normal());
          let pose;
          if (weights.observation_version >= 2) {
            const x = Math.max(0,Math.min(1,team[11+i*3]+.25*Math.tanh(action[0])));
            const y = Math.max(0,Math.min(1,team[12+i*3]+.25*Math.tanh(action[1])));
            pose = [x,y];
            if (weights.observation_version < 5) {
              const angle = action[2]*action[2]+action[3]*action[3] > 1e-12
                ? Math.atan2(action[3],action[2]) : Math.atan2(team[29+i*2],team[28+i*2]);
              pose.push(angle);
            }
          } else {
            const bounded = action.map(Math.tanh);
            pose = [(bounded[0]+1)/2,(bounded[1]+1)/2,Math.PI*bounded[2]];
          }
          let abilities = '';
          if (weights.observation_version === 4) {
            const rear = binary(mean[4]), blink = binary(mean[5]);
            pose.push(rear,blink);
            abilities = ' · 当前'+(local[121] ? '后射' : '前射');
            if (Boolean(rear) !== Boolean(local[121])) abilities += '→'+(rear ? '后射' : '前射');
            if (local[122] > 0) abilities += ' '+(3*local[122]).toFixed(1)+'s';
            abilities += ' · 闪现'+(local[123] > 0 ? (10*local[123]).toFixed(1)+'s' : '就绪');
            if (blink) abilities += '(请求)';
          }
          if (weights.observation_version >= 5) {
            abilities = ' · '+(local[121] ? '后射' : '前射')+' · 闪现'+
              (local[123] > 0 ? (10*local[123]).toFixed(1)+'s' : '就绪');
          }
          targets.push(pose);
          names.push((i+1)+' '+(local[0]
            ? '目标 ('+Math.round(pose[0]*100)+'%, '+Math.round(pose[1]*100)+'%)'+
              (pose.length >= 3 ? ' '+Math.round(pose[2]*180/Math.PI)+'°' : '')+abilities
            : '重生中'));
        }
        document.getElementById('hunter-moves').textContent = names.join(' · ');
        return {poses:targets};
      }
    };
    return;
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
        const stride = (obs.length-observationTeamSize)/3;
        const start = observationTeamSize+i*stride;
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
