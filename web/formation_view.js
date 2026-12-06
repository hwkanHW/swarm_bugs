// Sample the same team and individual actors as formation_ppo.py.
(() => {
  const weights = window.teamPolicyWeights;
  if (!weights) {
    console.error('权重加载失败，请刷新');
    return;
  }
  // Keep double precision and accumulation order identical to the JSON evaluator.
  const layers=Object.create(null);
  for (const name of ['hidden','actor','local_hidden','local_actor','pose_actor','joint_hidden','joint_actor']) {
    const rows=weights[name+'.weight'];
    if (!rows) continue;
    const width=rows[0].length, data=new Float64Array(rows.length*width);
    for (let i=0;i<rows.length;i++) data.set(rows[i],i*width);
    layers[name]={width,data,bias:weights[name+'.bias'],out:new Float64Array(rows.length)};
  }
  function linear(input, name) {
    const {width,data,bias,out}=layers[name];
    for (let i=0;i<out.length;i++) {
      let sum=bias[i];
      const start=i*width;
      for (let j=0;j<width;j++) sum += data[start+j]*input[j];
      out[i]=sum;
    }
    return out;
  }
  function activate(values) {
    for (let i=0;i<values.length;i++) values[i]=Math.tanh(values[i]);
    return values;
  }
  if (weights['joint_actor.weight']) {
    const features=new Float64Array(layers.joint_hidden.width),draw=new Uint32Array(2);
    const deviations=weights.joint_log_std.map(v=>Math.exp(Math.max(-3,Math.min(1,v))));
    window.wbFormation={
      observationVersion:5,
      controlHz:weights.control_hz ?? 1,
      reactiveControl:Boolean(weights.reactive_control ?? 0),
      choose(obs) {
        for (let j=0;j<features.length;j++) features[j]=obs[j];
        const mean=linear(activate(linear(features,'joint_hidden')),'joint_actor');
        const action=deviations.map((std,j)=>{
          crypto.getRandomValues(draw);
          const u=(draw[0]+.5)/4294967296,v=(draw[1]+.5)/4294967296;
          return mean[j]+std*Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);
        });
        const poses=[];
        for (let i=0;i<3;i++) {
          poses.push(obs[i*6] ? [
            Math.max(0,Math.min(1,obs[i*6+1]+.25*Math.tanh(action[i*2]))),
            Math.max(0,Math.min(1,obs[i*6+2]+.25*Math.tanh(action[i*2+1])))
          ] : [0,0]);
        }
        return {poses};
      }
    };
    return;
  }
  const observationTeamSize = 34;
  const localInputs = weights['local_hidden.weight']
    ? weights['local_hidden.weight'][0].length - (weights['hidden.weight']?.[0].length ?? 34)
    : 0;
  if (weights['pose_actor.weight']) {
    const normalDraw=new Uint32Array(2), binaryDraw=new Uint32Array(1);
    const standardDeviations=weights.pose_log_std.map(v=>Math.exp(Math.max(-3,Math.min(1,v))));
    let featureStride=0, featureIndices;
    const features=new Float64Array(layers.local_hidden.width);
    function poseFeatures(obs,index,start,stride) {
      if (weights.observation_version >= 6) {
        for (let j=0;j<features.length;j++) features[j]=obs[start+j];
      } else if (weights.observation_version >= 3) {
        if (featureStride !== stride) {
          featureStride=stride;
          featureIndices=Array.from({length:3},(_,hunter)=>weights.input_indices.map(j=> {
            if (j < 34) return j;
            if (j < 155) return 34+hunter*stride+j-34;
            if (j < 157) return 11+hunter*3+j-155;
            return 34+hunter*stride+121+j-157;
          }));
        }
        const indices=featureIndices[index];
        for (let j=0;j<features.length;j++) features[j]=obs[indices[j]];
      } else {
        for (let j=0;j<34;j++) features[j]=obs[j];
        for (let j=0;j<localInputs;j++) features[34+j]=obs[start+j];
      }
      return features;
    }
    function normal() {
      const draw = crypto.getRandomValues(normalDraw);
      const u = (draw[0]+.5)/4294967296;
      const v = (draw[1]+.5)/4294967296;
      return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);
    }
    function binary(logit) {
      const draw = crypto.getRandomValues(binaryDraw)[0]/4294967296;
      return Number(draw < 1/(1+Math.exp(-logit)));
    }
    window.wbFormation = {
      observationVersion: weights.observation_version >= 6 ? 4 : weights.observation_version >= 4 ? 3 : Math.min(weights.observation_version ?? 1, 2),
      controlHz: weights.control_hz ?? 1,
      reactiveControl: Boolean(weights.reactive_control ?? 0),
      choose(obs) {
        const team = obs.slice(0,34);
        const targets = [];
        const stride = (obs.length-observationTeamSize)/3;
        for (let i=0; i<3; i++) {
          const start = observationTeamSize+i*stride;
          const h = activate(linear(poseFeatures(obs,i,start,stride),'local_hidden'));
          const mean = linear(h,'pose_actor');
          const action = standardDeviations.map((std,j)=>mean[j]+std*normal());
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
          if (weights.observation_version === 4) {
            const rear = binary(mean[4]), blink = binary(mean[5]);
            pose.push(rear,blink);
          }
          targets.push(pose);
        }
        return {poses:targets};
      }
    };
    return;
  }
  window.wbFormation = {
    choose(obs) {
      const team = obs.slice(0,weights['hidden.weight'][0].length);
      const h = activate(linear(team,'hidden'));
      const logits = linear(h,'actor');
      const groupProbability = 1 / (1 + Math.exp(logits[0]-logits[1]));
      const uniform = crypto.getRandomValues(new Uint32Array(1))[0]/4294967296;
      const mode = Number(uniform < groupProbability);
      if (!weights['local_actor.weight']) return mode;
      const moves = [mode];
      for (let i=0; i<3; i++) {
        const stride = (obs.length-observationTeamSize)/3;
        const start = observationTeamSize+i*stride;
        const local = obs.slice(start,start+stride);
        const hunter = team.length === 10
          ? [local[0], local[1], local[2], local[4] < 0 ? 1 : Math.min(1,local[4]), local[3]]
          : local.slice(0,weights['local_hidden.weight'][0].length-team.length);
        const features = team.concat(hunter);
        const h = activate(linear(features,'local_hidden'));
        const logits = linear(h,'local_actor');
        for (let action=3; action<logits.length; action++) {
          const target = action-3;
          if (target === i || !local[0] || !team[10+target*3]) logits[action] = -Infinity;
        }
        const maxLogit=Math.max(...logits);
        const exp = logits.map(v=>Math.exp(v-maxLogit));
        let draw = crypto.getRandomValues(new Uint32Array(1))[0]/4294967296 * exp.reduce((a,b)=>a+b,0);
        const move = exp.findIndex(weight => (draw -= weight) < 0);
        moves.push(move);
      }
      return moves;
    }
  };
})();
