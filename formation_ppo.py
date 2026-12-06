"""Centralized PPO target positions for a three-sprite arcade team."""
import argparse
import math
import json
import os
import shutil
import subprocess
import sys
import tempfile
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, Independent, Normal

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "checkpoints" / "hunters"
TEAM_FEATURES = 34
HUNTER_FEATURES = 92
POSE_FEATURES = 121
FORMATION_FEATURES = 99
CENTRAL_FEATURES = 96
OBSERVATION_PROFILES = ('full', 'reduced', 'compact', 'bugs6', 'shots5', 'history2', 'formation', 'central')
CONTROL_RATES = tuple(hz for hz in range(1, 61) if 60 % hz == 0)


def pose_input_indices(profile, abilities=False):
    if profile == 'central':
        return [index for index in pose_input_indices('formation') if index not in (1020, 1021, 1022)]
    if profile == 'formation':
        # Semantic IDs allow safe migration without confusing new grid fields
        # with the old local enemy/projectile slots. Positions and arena match.
        states = [field for i in range(3) for field in
                  (10+3*i, 11+3*i, 12+3*i, 1000+2*i, 1001+2*i, 1010+i)]
        return (states + list(range(1020, 1023)) + [8, 9] +
                [field for i in range(3) for field in (1030+i, 1040+i)] +
                list(range(1100, 1164)) + list(range(1200, 1206)))
    # Canonical fields are [team 34, local 121, own x/y, optional ability state 3].
    extra = [157, 158, 159] if abilities else []
    if profile == 'full':
        return list(range(157)) + extra
    if profile not in OBSERVATION_PROFILES:
        raise ValueError(f'Unknown observation profile: {profile}')
    team = [i for i in range(TEAM_FEATURES) if i not in (2, 3, 6, 7, 19, 20, 21)]
    bugs = 6 if profile in ('bugs6', 'compact') else 10
    shots = 5 if profile in ('shots5', 'compact') else 10
    history = 2 if profile in ('history2', 'compact') else 4
    # Keep the latest history snapshots, own motion and complete object slots.
    local = [0, *range(18-4*history, 21), *range(21, 21+3*bugs), *range(51, 51+7*shots)]
    return team + [TEAM_FEATURES+i for i in local] + [155, 156] + extra


class Games:
    def __init__(self, workers=1, bug_count=19, optimized=False, abilities=False, control_hz=1, reactive_control=False,
                 formation=False, central=False):
        if type(control_hz) is not int or control_hz not in CONTROL_RATES:
            raise ValueError('control_hz must be a positive integer divisor of 60')
        self.bug_count = bug_count
        self.limit = workers
        self.workers = []
        self.batch_size = 0
        self.observation_mode = 'central' if central else 'formation' if formation else 'abilities' if abilities else 'optimized' if optimized else 'legacy'
        self.control_hz = control_hz
        self.reactive_control = reactive_control

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        for worker in self.workers:
            if exc_type is not None and worker.poll() is None:
                worker.terminate()
            try:
                worker.stdin.close()
            except BrokenPipeError:
                pass
        for worker in self.workers:
            worker.wait()
            worker.stdout.close()

    def request(self, *, seeds=None, actions=None):
        if seeds is not None:
            self.batch_size = len(seeds)
        elif actions is None or len(actions) != self.batch_size:
            raise ValueError("expected one action per initialized game")
        count = min(self.limit, self.batch_size)
        if count < 1:
            raise ValueError("empty game batch")
        while len(self.workers) < count:
            self.workers.append(subprocess.Popen(
                ["node", str(ROOT / "game" / "formation_worker.cjs"), str(self.bug_count), self.observation_mode,
                 str(self.control_hz), 'reactive' if self.reactive_control else 'target'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
        key, items = ("seeds", seeds) if seeds is not None else ("actions", actions)
        # Submit every shard before reading any replies. Each pipe drives a distinct CPU process.
        workers = self.workers[:count]
        for i, worker in enumerate(workers):
            start = i*self.batch_size//count
            stop = (i+1)*self.batch_size//count
            worker.stdin.write(json.dumps({key: items[start:stop]}) + "\n")
            worker.stdin.flush()
        result = {"obs": [], "rewards": []}
        for worker in workers:
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError(f"Game worker {worker.pid} exited during sampling")
            shard = json.loads(line)
            for field in result:
                result[field].extend(shard[field])
        return result


class TeamPolicy(nn.Module):
    def __init__(self, team_features=TEAM_FEATURES):
        super().__init__()
        if team_features not in (10, 22, 28, TEAM_FEATURES):
            raise ValueError(f"Unsupported team observation size {team_features}")
        self.hidden = nn.Linear(team_features, 32)
        self.actor = nn.Linear(32, 2)
        self.value = nn.Linear(32, 1)
        nn.init.orthogonal_(self.actor.weight, gain=.01)
        nn.init.zeros_(self.actor.bias)

        hunter_features = {10: 5, 22: 16, 28: HUNTER_FEATURES, TEAM_FEATURES: HUNTER_FEATURES}[team_features]
        self.local_hidden = nn.Linear(team_features + hunter_features, 32)
        self.local_actor = nn.Linear(32, 6 if team_features >= 28 else 3)
        self.local_value = nn.Linear(32, 1)
        nn.init.orthogonal_(self.local_actor.weight, gain=.01)
        nn.init.zeros_(self.local_actor.bias)
        self.legacy = False

    def forward(self, obs):
        team = obs[..., :self.hidden.in_features]
        h = self.hidden(team).tanh()
        local = obs[..., TEAM_FEATURES:].unflatten(-1, (3, HUNTER_FEATURES))
        if self.hidden.in_features == 10:
            # Earlier checkpoints used one clipped distance before the dash cooldown.
            nearest = local[..., 4:5]
            nearest = torch.where(nearest < 0, 1., nearest.clamp(max=1))
            local = torch.cat((local[..., :3], nearest, local[..., 3:4]), -1)
        elif self.hidden.in_features == 22:
            local = local[..., :16]
        features = torch.cat((team.unsqueeze(-2).expand(*local.shape[:-1], -1), local), -1)
        individual = self.local_hidden(features).tanh()
        moves = self.local_actor(individual)
        if moves.size(-1) == 6:
            online = local[..., 0].bool()
            other = ~torch.eye(3, dtype=torch.bool, device=obs.device)
            available = online.unsqueeze(-1) & online.unsqueeze(-2) & other
            support = moves[..., 3:].masked_fill(~available, -1e9)
            moves = torch.cat((moves[..., :3], support), -1)
        group = nn.functional.pad(self.actor(h), (0,moves.size(-1)-2), value=-1e9)
        logits = torch.cat((group.unsqueeze(-2), moves), -2)
        values = torch.cat((self.value(h), self.local_value(individual).squeeze(-1)), -1)
        return Categorical(logits=logits), values

    def load_policy_weights(self, state):
        state = dict(state)
        old_team = state['hidden.weight'].shape[1]
        new_team = self.hidden.in_features
        if old_team == 28 and new_team == TEAM_FEATURES:
            # Insert heading columns after the original team fields. Initialize
            # them at zero so old checkpoint predictions are preserved.
            state['hidden.weight'] = nn.functional.pad(state['hidden.weight'], (0, new_team-old_team))
        key = "local_hidden.weight"
        if key in state and new_team >= 28:
            weight = state[key]
            local = weight[:, old_team:]
            if local.shape[1] not in (16, 42, HUNTER_FEATURES):
                raise ValueError('Unsupported local observation layout')
            team = nn.functional.pad(weight[:, :old_team], (0, new_team-old_team))
            local = nn.functional.pad(local, (0, HUNTER_FEATURES-local.shape[1]))
            state[key] = torch.cat((team, local), -1)
        self.load_state_dict(state, strict=not self.legacy)


class PoseActionDistribution:
    def __init__(self, continuous, choices):
        self.continuous = continuous
        self.choices = choices

    def sample(self):
        return torch.cat((self.continuous.sample(), self.choices.sample()), -1)

    @property
    def mean(self):
        # Greedy binary decisions accompany the continuous policy mean.
        bits = (self.choices.base_dist.probs > .5).to(self.continuous.mean.dtype)
        return torch.cat((self.continuous.mean, bits), -1)

    def log_prob(self, action):
        return self.continuous.log_prob(action[..., :4]) + self.choices.log_prob(action[..., 4:])

    def entropy(self):
        return self.continuous.entropy() + self.choices.entropy()


class PosePolicy(nn.Module):
    legacy = False
    centralized = False

    def __init__(self, optimized=True, profile=None, version=None, control_hz=None, reactive_control=None):
        super().__init__()
        if profile is None:
            profile = 'formation' if optimized and (version is None or version >= 6) else 'reduced'
        if profile == 'central':
            raise ValueError('Use JointPosePolicy for the centralized profile')
        self.optimized = optimized
        self.version = version if version is not None else 6 if optimized and profile == 'formation' else 5 if optimized else 1
        if self.version >= 7:
            raise ValueError('Use JointPosePolicy for centralized checkpoints')
        if self.version >= 6 and profile != 'formation':
            raise ValueError('Observation version 6 requires the formation profile')
        if self.version < 6 and self.version >= 3 and profile == 'formation':
            raise ValueError('The formation profile requires observation version 6')
        hz = control_hz if control_hz is not None else 1
        if type(hz) is not int or hz not in CONTROL_RATES:
            raise ValueError('control_hz must be a positive integer divisor of 60')
        self.register_buffer('control_hz', torch.tensor(hz))
        reactive = reactive_control if reactive_control is not None else version is None and optimized
        self.register_buffer('reactive_control', torch.tensor(int(reactive)))
        self.local_features = POSE_FEATURES if optimized else HUNTER_FEATURES
        if self.version >= 4:
            self.local_features += 3
        if self.version >= 6:
            self.local_features = FORMATION_FEATURES
        self.register_buffer('observation_version', torch.tensor(self.version))
        inputs = TEAM_FEATURES + self.local_features
        if self.version >= 3:
            indices = pose_input_indices(profile, abilities=self.version >= 4)
            self.register_buffer('input_indices', torch.tensor(indices))
            self.register_buffer('observation_profile', torch.tensor(OBSERVATION_PROFILES.index(profile)))
            inputs = len(indices)
        self.local_hidden = nn.Linear(inputs, 32)
        continuous_outputs = 2 if self.version >= 5 else 4 if optimized else 3
        self.pose_actor = nn.Linear(32, 6 if self.version == 4 else continuous_outputs)
        self.pose_log_std = nn.Parameter(torch.full((continuous_outputs,), -.7))
        self.local_value = nn.Linear(32, 1)
        nn.init.orthogonal_(self.pose_actor.weight, gain=.01)
        nn.init.zeros_(self.pose_actor.bias)
        if optimized and self.version < 5:
            with torch.no_grad():
                self.pose_actor.bias[2] = 1
                if self.version == 4:
                    self.pose_actor.bias[5] = -2

    def forward(self, obs):
        local = obs[..., TEAM_FEATURES:].unflatten(-1, (3, self.local_features))
        team = obs[..., :TEAM_FEATURES].unsqueeze(-2).expand(*local.shape[:-1], -1)
        features = torch.cat((team, local), -1)
        if self.version >= 6:
            features = local
        elif self.version >= 3:
            positions = obs[..., 10:19].unflatten(-1, (3, 3))[..., 1:]
            features = torch.cat((team, local[..., :POSE_FEATURES], positions, local[..., POSE_FEATURES:]), -1)
            features = features.index_select(-1, self.input_indices)
        h = self.local_hidden(features).tanh()
        mean = self.pose_actor(h)
        continuous = mean[..., :len(self.pose_log_std)]
        policy = Independent(Normal(continuous, self.pose_log_std.clamp(-3, 1).exp()), 1)
        if self.version == 4:
            choices = Independent(Bernoulli(logits=mean[..., 4:]), 1)
            policy = PoseActionDistribution(policy, choices)
        return policy, self.local_value(h).squeeze(-1)

    def targets(self, action, obs=None):
        if not self.optimized:
            bounded = action.tanh()
            return torch.cat(((bounded[..., :2]+1)/2, math.pi*bounded[..., 2:]), -1)
        # Learn local displacements, but send absolute global positions to the controller.
        positions = obs[..., 10:19].unflatten(-1, (3, 3))[..., 1:]
        target_xy = (positions + .25*action[..., :2].tanh()).clamp(0, 1)
        if self.version >= 5:
            return target_xy
        headings = obs[..., 28:34].unflatten(-1, (3, 2))
        fallback = torch.atan2(headings[..., 1], headings[..., 0])
        angle = torch.atan2(action[..., 3], action[..., 2])
        angle = torch.where(action[..., 2:4].square().sum(-1) > 1e-12, angle, fallback)
        pose = torch.cat((target_xy, angle.unsqueeze(-1)), -1)
        return torch.cat((pose, action[..., 4:]), -1) if self.version >= 4 else pose

    def initialize(self, state):
        if 'joint_actor.weight' in state:
            raise ValueError('Centralized checkpoints require JointPosePolicy and the central profile')
        if self.version >= 3:
            old_version = int(state.get('observation_version', 1))
            if old_version < 2:
                previous = PosePolicy(version=2)
                previous.initialize(state)
                state = previous.state_dict()
            state = dict(state)
            old_weight = state['local_hidden.weight']
            old_indices = state.get('input_indices', torch.arange(old_weight.shape[1]))
            columns = {int(index):i for i,index in enumerate(old_indices)}
            weight = torch.zeros_like(self.local_hidden.weight)
            for new_col, index in enumerate(self.input_indices.tolist()):
                if index in columns:
                    weight[:, new_col] = old_weight[:, columns[index]]
            state['local_hidden.weight'] = weight
            if self.version >= 6 and old_version < 6:
                shared = sum(index in columns for index in self.input_indices.tolist())
                print(f'Migrated {shared}/{len(self.input_indices)} compatible input columns; '
                      'new formation fields start with zero weights.', flush=True)
            old_outputs = state['pose_actor.weight'].shape[0]
            if self.version >= 5 and old_outputs in (4, 6):
                state['pose_actor.weight'] = state['pose_actor.weight'][:2]
                state['pose_actor.bias'] = state['pose_actor.bias'][:2]
                state['pose_log_std'] = state['pose_log_std'][:2]
                old_outputs = 2
            if old_outputs != self.pose_actor.out_features:
                if old_outputs != 4 or self.pose_actor.out_features != 6:
                    raise ValueError('Unsupported target action layout')
                actor_weight = self.pose_actor.weight.detach().clone()
                actor_bias = self.pose_actor.bias.detach().clone()
                actor_weight[:4] = state['pose_actor.weight']
                actor_bias[:4] = state['pose_actor.bias']
                state['pose_actor.weight'] = actor_weight
                state['pose_actor.bias'] = actor_bias
            for key in ('observation_version', 'observation_profile', 'input_indices', 'control_hz', 'reactive_control'):
                state[key] = getattr(self, key)
            self.load_state_dict(state)
            return
        if self.optimized and int(state.get('observation_version', 1)) == 2:
            self.load_state_dict({**state, 'control_hz': self.control_hz, 'reactive_control': self.reactive_control})
            return
        if self.optimized:
            if 'pose_actor.weight' in state:
                old_weight = state['local_hidden.weight']
                if old_weight.shape[1] not in (76, 126):
                    raise ValueError('Unsupported pose observation layout')
                value_state = {k.removeprefix('local_value.'):v for k,v in state.items() if k.startswith('local_value.')}
            else:
                previous = TeamPolicy()
                previous.load_policy_weights(state)
                old_weight = previous.local_hidden.weight
                value_state = previous.local_value.state_dict()
            # Only migrate fields with the same meaning. The new coordinate,
            # threat and motion fields start with zero weights.
            weight = torch.zeros_like(self.local_hidden.weight)
            weight[:, :TEAM_FEATURES] = old_weight[:, :TEAM_FEATURES]
            weight[:, TEAM_FEATURES] = old_weight[:, TEAM_FEATURES]
            weight[:, TEAM_FEATURES+1] = old_weight[:, TEAM_FEATURES+3]
            weight[:, TEAM_FEATURES+2:TEAM_FEATURES+18] = old_weight[:, TEAM_FEATURES+26:TEAM_FEATURES+42]
            with torch.no_grad():
                self.local_hidden.weight.copy_(weight)
                self.local_hidden.bias.copy_(state['local_hidden.bias'])
            self.local_value.load_state_dict(value_state)
            print('Migrated compatible encoder/value weights; new target output head initialized.', flush=True)
            return
        if 'pose_actor.weight' in state:
            state = dict(state)
            key = 'local_hidden.weight'
            old_inputs = state[key].shape[1]
            if old_inputs not in (76, self.local_hidden.in_features):
                raise ValueError('Unsupported pose observation layout')
            # Bullet features are appended to each sprite's original inputs.
            state[key] = nn.functional.pad(state[key], (0, self.local_hidden.in_features-old_inputs))
            state.setdefault('observation_version', self.observation_version)
            state.setdefault('control_hz', self.control_hz)
            state.setdefault('reactive_control', self.reactive_control)
            self.load_state_dict(state)
            return
        if state['hidden.weight'].shape[1] not in (28, TEAM_FEATURES):
            raise ValueError('Pose initialization requires a 28- or 34-feature team policy')
        previous = TeamPolicy()
        previous.load_policy_weights(state)
        self.local_hidden.load_state_dict(previous.local_hidden.state_dict())
        self.local_value.load_state_dict(previous.local_value.state_dict())


class MaskedJointNormal:
    """One joint likelihood; unavailable sprite coordinates contribute no gradient."""
    def __init__(self, mean, std, online):
        self.base_dist = Normal(mean, std)
        self.mask = online.repeat_interleave(2, -1).to(mean.dtype)

    @property
    def mean(self):
        return self.base_dist.mean

    def sample(self):
        return self.base_dist.sample()

    def log_prob(self, action):
        return (self.base_dist.log_prob(action)*self.mask).sum(-1)

    def entropy(self):
        return (self.base_dist.entropy()*self.mask).sum(-1)


class JointPosePolicy(PosePolicy):
    """One team encoder, a six-coordinate actor and one team value head."""
    centralized = True

    def __init__(self, control_hz=1, reactive_control=True):
        nn.Module.__init__(self)
        if type(control_hz) is not int or control_hz not in CONTROL_RATES:
            raise ValueError('control_hz must be a positive integer divisor of 60')
        self.optimized = True
        self.version = 7
        self.local_features = CENTRAL_FEATURES
        for name, value in (('observation_version', 7), ('control_hz', control_hz),
                            ('reactive_control', int(reactive_control)),
                            ('observation_profile', OBSERVATION_PROFILES.index('central'))):
            self.register_buffer(name, torch.tensor(value))
        self.register_buffer('input_indices', torch.tensor(pose_input_indices('central')))
        self.joint_hidden = nn.Linear(CENTRAL_FEATURES, 96)
        self.joint_actor = nn.Linear(96, 6)
        self.joint_value = nn.Linear(96, 1)
        self.joint_log_std = nn.Parameter(torch.full((6,), -.7))
        nn.init.orthogonal_(self.joint_actor.weight, gain=.01)
        nn.init.zeros_(self.joint_actor.bias)

    def online(self, obs):
        return obs[..., :18].unflatten(-1, (3, 6))[..., 0].bool()

    def forward(self, obs):
        h = self.joint_hidden(obs).tanh()
        mean = self.joint_actor(h)
        policy = MaskedJointNormal(mean, self.joint_log_std.clamp(-3, 1).exp(), self.online(obs))
        return policy, self.joint_value(h).squeeze(-1)

    def targets(self, action, obs=None):
        positions = obs[..., :18].unflatten(-1, (3, 6))[..., 1:3]
        target = (positions+.25*action.unflatten(-1, (3, 2)).tanh()).clamp(0, 1)
        return torch.where(self.online(obs).unsqueeze(-1), target, positions)

    def initialize(self, state):
        if 'joint_actor.weight' in state:
            metadata = {key:getattr(self, key) for key in
                        ('observation_version', 'observation_profile', 'input_indices', 'control_hz', 'reactive_control')}
            self.load_state_dict({**state, **metadata})
            return
        # Fold each old identity embedding into its hidden bias. All six actor
        # rows can then learn from every hidden unit, including other roles.
        previous = PosePolicy(profile='formation', control_hz=int(self.control_hz),
                              reactive_control=bool(self.reactive_control)).to(self.joint_hidden.weight.device)
        previous.initialize(state)
        keep = [i for i, index in enumerate(previous.input_indices.tolist()) if index not in (1020, 1021, 1022)]
        identity = [previous.input_indices.tolist().index(1020+i) for i in range(3)]
        with torch.no_grad():
            self.joint_actor.weight.zero_()
            for i in range(3):
                block = slice(i*32, (i+1)*32)
                self.joint_hidden.weight[block].copy_(previous.local_hidden.weight[:, keep])
                self.joint_hidden.bias[block].copy_(previous.local_hidden.bias+previous.local_hidden.weight[:, identity[i]])
                self.joint_actor.weight[i*2:i*2+2, block].copy_(previous.pose_actor.weight)
                self.joint_actor.bias[i*2:i*2+2].copy_(previous.pose_actor.bias)
                self.joint_log_std[i*2:i*2+2].copy_(previous.pose_log_std)
                self.joint_value.weight[:, block].copy_(previous.local_value.weight/3)
            self.joint_value.bias.copy_(previous.local_value.bias)
        print('Migrated the shared actor into one 96-input, 6-output team policy; '
              'initialized the team critic from the mean of old values.', flush=True)


def policy_online(model, obs):
    if getattr(model, 'centralized', False):
        return model.online(obs)
    if isinstance(model, PosePolicy) and model.version >= 6:
        return obs[..., 10:19:3].bool()
    stride = model.local_features if isinstance(model, PosePolicy) else HUNTER_FEATURES
    return obs[..., TEAM_FEATURES::stride].bool()


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        write(name)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def save(model, checkpoint):
    state = model.state_dict()
    write_atomic(checkpoint, lambda path: torch.save(state, path))
    # Exactly the same stochastic actor in the browser, without running a GPU server.
    params = {k: v.tolist() for k, v in state.items() if "value" not in k}
    write_atomic(checkpoint.with_suffix(".json"), lambda path: path.write_text(json.dumps(params)))


@torch.no_grad()
def game_steps(model, games, seeds, device, mode, seconds):
    if isinstance(model, PosePolicy) and int(model.control_hz) != games.control_hz:
        raise ValueError('sampler control_hz must match the policy checkpoint')
    if isinstance(model, PosePolicy) and bool(model.reactive_control) != games.reactive_control:
        raise ValueError('sampler reactive_control must match the policy checkpoint')
    if isinstance(model, PosePolicy):
        expected = 'central' if model.centralized else 'formation' if model.version >= 6 else None
        if expected and games.observation_mode != expected:
            raise ValueError('sampler observation mode must match the policy checkpoint')
        if not expected and games.observation_mode in ('formation', 'central'):
            raise ValueError('sampler observation mode must match the policy checkpoint')
    obs = games.request(seeds=seeds)["obs"]
    for _ in range(seconds * games.control_hz):
        x = torch.tensor(obs, device=device, dtype=torch.float32)
        policy, value = model(x)
        pose_control = isinstance(model, PosePolicy)
        greedy = policy.mean if pose_control else policy.logits.argmax(-1)
        action = policy.sample() if mode == "sample" else greedy
        if mode in ("original", "split", "group"):
            fixed = {"original": None, "split": 0, "group": 1}
            choices = [fixed[mode]] * len(seeds)
        elif pose_control:
            choices = [{'poses': poses} for poses in model.targets(action, x).tolist()]
        else:
            choices = action[:, 0].tolist() if model.legacy else action.tolist()
        step = games.request(actions=choices)
        reward = torch.tensor(step["rewards"], device=device, dtype=torch.float32)
        obs = step["obs"]
        yield x, action, policy, value, reward, obs


@torch.no_grad()
def rollout(model, games, seeds, device, mode, seconds=10):
    batch = [(x, action, policy.log_prob(action), value, reward)
             for x, action, policy, value, reward, _ in game_steps(model, games, seeds, device, mode, seconds)]
    return tuple(map(torch.stack, zip(*batch)))


def rolling_kill_rate(kills, control_hz, window_s):
    if type(control_hz) is not int or control_hz < 1 or type(window_s) is not int or window_s < 1:
        raise ValueError('control_hz and window_s must be positive integers')
    window_steps = control_hz * window_s
    recent = kills.cumsum(0)
    if len(kills) > window_steps:
        totals = recent.clone()
        recent[window_steps:] -= totals[:-window_steps]
    # The pre-episode part of the fixed window contains zero kills.
    return recent / window_s


def kill_rate_shortfall_penalty(kill_rate, control_hz, window_s, target_per_s, weight):
    if type(control_hz) is not int or control_hz < 1 or type(window_s) is not int or window_s < 1:
        raise ValueError('control_hz and window_s must be positive integers')
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in (target_per_s, weight)):
        raise ValueError('kill-rate target and penalty weight must be finite and nonnegative')
    penalty = (target_per_s-kill_rate).clamp_min(0)*weight/control_hz
    # Do not charge for the initial window, before an action has a full history.
    penalty[:window_s*control_hz] = 0
    return penalty


def hunter_rewards(kills, deaths, penalty, teammate_weight, multi_down_seconds, multi_down_penalty,
                   combos=0, combo_bonus=0.0, lost_upgrades=0, death_level_weight=0.0,
                   kill_rate_bonus=0, kill_rate_penalty=0):
    weighted_deaths = deaths + death_level_weight * lost_upgrades
    team_cost = weighted_deaths.sum(-1, keepdim=True)
    individual_cost = weighted_deaths + teammate_weight * (team_cost - weighted_deaths)
    shared_reward = kills + combos * combo_bonus + kill_rate_bonus - kill_rate_penalty - multi_down_penalty * multi_down_seconds
    return shared_reward - penalty * torch.cat((team_cost, individual_cost), -1)


def show_training_progress(update, total, metrics="", saved=False):
    interactive = sys.stdout.isatty()
    width = shutil.get_terminal_size().columns if interactive else 100
    status = f"{100 * update // total:3d}% {update}/{total}"
    if metrics:
        status += " " + metrics
    if saved:
        status += " saved"
    bar_width = max(1, min(20, width - len(status) - 4))
    complete = update * bar_width // total
    bar = "#" * complete + "-" * (bar_width - complete)
    prefix = "\r\033[K" if interactive else ""
    end = "\n" if update == total or not interactive else ""
    print(f"{prefix}[{bar}] {status}", end=end, flush=True)


def train(model, games, cfg, device, checkpoint):
    # Keep rollout randomness aligned when comparing input profiles.
    torch.manual_seed(cfg['seed'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    seconds = cfg["train_seconds"]
    print(f"Training rollout: {cfg['envs']} games x {seconds} game seconds x {games.control_hz} decisions/s per update", flush=True)
    show_training_progress(0, cfg["updates"])
    for update in range(1, cfg["updates"]+1):
        # Sample independently on paired game seeds to reduce variation from
        # the initial screen and slime layout without changing action probabilities.
        pairs = (cfg["envs"]+1)//2
        start = cfg["seed"] + (update-1)*pairs
        seeds = [start+i//2 for i in range(cfg["envs"])]
        x, acts, logp, values, counts = rollout(model, games, seeds, device, "sample", seconds)
        kills, deaths = counts[..., :1], counts[..., 1:4]
        kill_rate = rolling_kill_rate(kills, games.control_hz, cfg.get('kill_rate_window_s', 5))
        kill_rate_bonus = cfg.get('kill_rate_reward_weight', 1.0) * kill_rate / games.control_hz
        kill_rate_penalty = kill_rate_shortfall_penalty(kill_rate, games.control_hz,
            cfg.get('kill_rate_window_s', 5), cfg.get('kill_rate_target_per_s', 1.0),
            cfg.get('kill_rate_shortfall_penalty_weight', 1.0))
        penalty = cfg.get("death_penalty", 1.0)
        rewards = hunter_rewards(kills, deaths, penalty, cfg.get("teammate_death_weight", 0.0),
                                 counts[..., 4:5], cfg.get("multi_down_penalty_per_s", 0.0),
                                 counts[..., 5:6], cfg.get("formation_combo_bonus", 0.0),
                                 counts[..., 6:9], cfg.get("death_level_weight", 0.0),
                                 kill_rate_bonus=kill_rate_bonus, kill_rate_penalty=kill_rate_penalty)
        if getattr(model, 'centralized', False):
            rewards = rewards[..., 0]
        elif isinstance(model, PosePolicy):
            rewards = rewards[..., 1:]
        next_value = torch.zeros_like(values[-1])
        gae = torch.zeros_like(next_value)
        advantages = torch.empty_like(values)
        trace_decay = .85 ** (1 / games.control_hz)
        for t in reversed(range(len(rewards))):
            gae = rewards[t]/10 + next_value-values[t] + trace_decay*gae
            advantages[t] = gae
            next_value = values[t]
        returns = (advantages+values).flatten(0,1)
        # Use the other trajectory as an action-independent baseline.
        paired = 2*(cfg["envs"]//2)
        centered = advantages.clone()
        centered[:, :paired:2] -= advantages[:, 1:paired:2]
        centered[:, 1:paired:2] -= advantages[:, :paired:2]
        adv = centered.flatten(0,1)/centered.std(unbiased=False).clamp_min(1e-4)
        clip = cfg["clip_ratio"]
        local_active = policy_online(model, x).flatten(0,1)
        mask = local_active.any(-1) if getattr(model, 'centralized', False) else local_active
        if not isinstance(model, PosePolicy):
            mask = torch.cat((torch.ones_like(local_active[:, :1]), local_active), -1)
        for _ in range(cfg["epochs"]):
            policy, estimate = model(x.flatten(0, 1))
            # Optimize probabilities of sampled latent actions. Their mapping
            # to controller targets is deterministic for both policies.
            ratio = (policy.log_prob(acts.flatten(0,1))-logp.flatten(0,1)).exp()
            gain = torch.minimum(ratio*adv, ratio.clamp(1-clip,1+clip)*adv)
            loss = ((-gain - .01*policy.entropy())*mask).sum()/mask.sum().clamp_min(1) + .5*(returns-estimate).square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
        saved = update % cfg["save_interval"] == 0 or update == cfg["updates"]
        if saved:
            save(model, checkpoint)
        rates = torch.stack((
            deaths.sum((0, 2)).mean(), kills.sum(0).mean(), counts[..., 5].sum(0).mean()
        )) * (10 / seconds)
        mean_deaths, mean_kills, mean_combos = rates.tolist()
        mean_reward = rewards.sum(0).mean().item()*10/seconds
        mean_rate_bonus = kill_rate_bonus.sum(0).mean().item()*10/seconds
        mean_rate_penalty = -kill_rate_penalty.sum(0).mean().item()*10/seconds
        metrics = (f"deaths/10s={mean_deaths:.3f} kills/10s={mean_kills:.2f} "
                   f"combos/10s={mean_combos:.2f} reward/10s={mean_reward:+.2f} "
                   f"kill_rate_bonus/10s={mean_rate_bonus:+.2f} "
                   f"kill_rate_penalty/10s={mean_rate_penalty:+.2f}")
        show_training_progress(update, cfg["updates"], metrics, saved)


def report_evaluation(label, totals, rounds, seconds, end_online, policy_mode, show_support):
    kills, deaths, combos, lost, down, respawns, groups, assists, eligible = totals.tolist()
    rate = 10 / (seconds * rounds)
    print(f"{label} rounds={rounds} seconds={seconds} mean kills/10s={kills*rate:.2f} "
          f"combos/10s={combos*rate:.2f} deaths/10s={deaths*rate:.3f} "
          f"lost_upgrades/10s={lost*rate:.3f} multi_down_s/10s={down*rate:.3f} "
          f"deaths/game={deaths/rounds:.2f} respawns/game={respawns/rounds:.2f} "
          f"end_online/game={end_online/rounds:.2f}"
          + (f" group decisions={int(groups)}/{rounds*seconds}" if policy_mode else "")
          + (f" support decisions={int(assists)}/{int(eligible)}" if show_support else ""), flush=True)


@torch.no_grad()
def evaluate(model, games, cfg, device, mode_filter="all"):
    rounds = cfg["eval_rounds"]
    seeds = list(range(1000000000+cfg["seed"], 1000000000+cfg["seed"]+rounds))
    seconds = cfg.get("eval_seconds", 10)
    interval = cfg.get("eval_report_every", 30)
    torch.manual_seed(cfg["seed"]+1)
    pose_control = isinstance(model, PosePolicy)
    defaults = ("greedy", "sample") if pose_control else ("original", "split", "group", "greedy", "sample")
    modes = defaults if mode_filter == "all" else (mode_filter,)
    for mode in modes:
        policy_mode = mode in ("greedy", "sample") and not pose_control
        show_support = policy_mode and model.local_actor.out_features == 6
        total = torch.zeros(9, dtype=torch.float64, device=device)
        window = torch.zeros_like(total)
        window_start = 0
        steps = game_steps(model, games, seeds, device, mode, seconds)
        for step_index, (obs, acts, _, _, counts, next_obs) in enumerate(steps, 1):
            online = policy_online(model, obs)
            eligible = online & (online.sum(-1, keepdim=True) >= 2)
            # Each death removes one online player, each respawn adds one.
            end_online = policy_online(model, torch.as_tensor(next_obs, device=device)).sum()
            deaths = counts[:, 1:4].sum()
            groups = acts.new_zeros(())
            assists = acts.new_zeros(())
            if not pose_control:
                groups = acts[:, 0].sum()
                assists = ((acts[:, 1:] >= 3) & eligible).sum()
            window += torch.stack((counts[:, 0].sum(), deaths, counts[:, 5].sum(),
                                   counts[:, 6:9].sum(), counts[:, 4].sum(),
                                   deaths + end_online - online.sum(), groups, assists, eligible.sum()))
            if step_index % games.control_hz:
                continue
            elapsed = step_index // games.control_hz
            if elapsed % interval == 0 or elapsed == seconds:
                total += window
                if seconds > interval:
                    report_evaluation(f"{mode} [{window_start},{elapsed})s", window, rounds,
                                      elapsed-window_start, end_online, policy_mode, show_support)
                window.zero_()
                window_start = elapsed
        report_evaluation(mode, total, rounds, seconds, end_online, policy_mode, show_support)


def preview_server(port, weights, bug_count):
    folder = Path(__file__).resolve().parent
    source = folder.parent / "umi_physical_validation" / "scripts" / "tools"
    pages = {
        "/": ("text/html; charset=utf-8", folder / "web" / "index.html"),
        "/formation_view.js": ("text/javascript; charset=utf-8", folder / "web" / "formation_view.js"),
        "/formation_effects.js": ("text/javascript; charset=utf-8", folder / "web" / "formation_effects.js"),
        "/projectile_renderer.js": ("text/javascript; charset=utf-8", folder / "web" / "projectile_renderer.js"),
        "/actor_renderer.js": ("text/javascript; charset=utf-8", folder / "web" / "actor_renderer.js"),
        "/scene_renderer.js": ("text/javascript; charset=utf-8", folder / "web" / "scene_renderer.js"),
        "/workbench.css": ("text/css; charset=utf-8", source / "workbench.css"),
        "/workbench_bug.js": ("text/javascript; charset=utf-8", source / "workbench_bug.js"),
    }
    assets = {route: (mime, path.read_bytes()) for route, (mime, path) in pages.items()}
    assets['/workbench_bug.js'] = ('text/javascript; charset=utf-8',
        subprocess.check_output(['node', str(folder / 'game' / 'game_source.cjs')]))

    assets["/arena-config.js"] = ("text/javascript", f"const bugCount = {bug_count};".encode())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            item = assets.get(self.path)
            if self.path == "/" and not weights.is_file():
                item = ("text/html; charset=utf-8",
                        '<meta charset="utf-8"><meta http-equiv="refresh" content="2"><p>等待训练权重保存…</p>'.encode())
            if self.path == "/team_policy.js":
                if not weights.is_file():
                    self.send_error(404)
                    return
                params = weights.read_bytes()
                item = "text/javascript", b"window.teamPolicyWeights=" + params + b";"
            if item is None:
                self.send_error(404)
                return
            mime, data = item
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or port == 0:
            raise
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    print(f"训练策略预览 http://127.0.0.1:{server.server_port}/", flush=True)
    return server


def watch(port, weights, bug_count):
    if not weights.is_file():
        raise SystemExit(f"找不到网页策略权重 {weights}")
    with preview_server(port, weights, bug_count) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "formation_config.json")
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--simulate", action="store_true", help="open the live original-game arena")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--checkpoint", type=Path, default=FOLDER / "latest_checkpoints.pt")
    p.add_argument("--init-checkpoint", type=Path, help="initialize a new training run with compatible policy weights")
    p.add_argument("--no-preview", action="store_true", help="train without a live arena")
    p.add_argument('--observation-profile', choices=OBSERVATION_PROFILES,
                   help='team inputs: central 96; per-drone inputs: formation 99, full 160, reduced 152, compact 97, bugs6 140, shots5 117, history2 144')
    p.add_argument('--control-hz', type=int, choices=CONTROL_RATES, help='training policy decisions per game second')
    p.add_argument('--reactive-control', action=argparse.BooleanOptionalAction, default=None,
                   help='use per-frame legacy evasion beneath policy targets during training')
    p.add_argument("--eval-mode", choices=("all","original","split","group","greedy","sample"), default="all")
    count_options = ("updates", "envs", "train_seconds", "bug_count", "workers", "save_interval", "seed",
                     "eval_rounds", "eval_seconds", "eval_report_every", "kill_rate_window_s")
    for name in count_options:
        p.add_argument("--"+name.replace("_","-"), type=int)
    p.add_argument("--teammate-death-weight", type=float)
    p.add_argument('--kill-rate-reward-weight', type=float, help='weight of time-integrated rolling team kills/second')
    p.add_argument('--kill-rate-target-per-s', type=float, help='minimum target team kills/second over the rolling window')
    p.add_argument('--kill-rate-shortfall-penalty-weight', type=float, help='penalty per missing team kill/second, integrated over time')
    args = p.parse_args(argv)
    if args.init_checkpoint and (args.eval or args.simulate):
        p.error("--init-checkpoint applies only to training")
    if args.observation_profile and (args.eval or args.simulate):
        p.error('--observation-profile applies only to training; evaluation uses checkpoint metadata')
    if args.control_hz is not None and (args.eval or args.simulate):
        p.error('--control-hz applies only to training; evaluation uses checkpoint metadata')
    if args.reactive_control is not None and (args.eval or args.simulate):
        p.error('--reactive-control applies only to training; evaluation uses checkpoint metadata')
    cfg = json.loads(args.config.read_text())
    profile = args.observation_profile or cfg.get('observation_profile', 'central')
    control_hz = args.control_hz if args.control_hz is not None else cfg.get('control_hz', 1)
    if type(control_hz) is not int or control_hz not in CONTROL_RATES:
        p.error('control_hz must be a positive integer divisor of 60')
    cfg['control_hz'] = control_hz
    reactive = args.reactive_control if args.reactive_control is not None else cfg.get('reactive_control', True)
    if type(reactive) is not bool:
        p.error('reactive_control must be a boolean')
    if profile not in OBSERVATION_PROFILES:
        p.error('unknown observation_profile in config')
    for name in count_options:
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if args.teammate_death_weight is not None:
        cfg["teammate_death_weight"] = args.teammate_death_weight
    if args.kill_rate_reward_weight is not None:
        cfg['kill_rate_reward_weight'] = args.kill_rate_reward_weight
    for key in ('kill_rate_target_per_s', 'kill_rate_shortfall_penalty_weight'):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    cfg.setdefault('kill_rate_window_s', 5)
    cfg.setdefault('kill_rate_reward_weight', 1.0)
    cfg.setdefault('kill_rate_target_per_s', 1.0)
    cfg.setdefault('kill_rate_shortfall_penalty_weight', 1.0)
    cfg.setdefault("workers", 1)
    cfg.setdefault("train_seconds", 10)
    cfg.setdefault("eval_seconds", 10)
    cfg.setdefault("eval_report_every", 30)
    bug_count = cfg.get("bug_count", 19)
    if type(bug_count) is not int or bug_count < 1:
        p.error("bug_count must be a positive integer")
    if args.eval and args.envs is not None and args.eval_rounds is None:
        cfg["eval_rounds"] = args.envs
    if args.simulate and not args.eval:
        watch(args.port, args.checkpoint.with_suffix(".json"), bug_count)
        return
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in
           ("workers","envs","epochs","updates","train_seconds","save_interval","eval_rounds","eval_seconds","eval_report_every","kill_rate_window_s")):
        p.error("counts must be positive integers")
    penalty = cfg.get("death_penalty", 1.0)
    rate_weight = cfg['kill_rate_reward_weight']
    if type(rate_weight) not in (int, float) or not math.isfinite(rate_weight) or rate_weight < 0:
        p.error('kill_rate_reward_weight must be finite and nonnegative')
    for key in ('kill_rate_target_per_s', 'kill_rate_shortfall_penalty_weight'):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            p.error(f'{key} must be finite and nonnegative')
    level_weight = cfg.get("death_level_weight", 0.0)
    if type(level_weight) not in (int, float) or not math.isfinite(level_weight) or level_weight < 0:
        p.error("death_level_weight must be finite and nonnegative")
    bonus = cfg.get("formation_combo_bonus", 0.0)
    if type(bonus) not in (int, float) or not math.isfinite(bonus) or bonus < 0:
        p.error("formation_combo_bonus must be finite and nonnegative")
    if not isinstance(penalty, (int,float)) or not math.isfinite(penalty) or penalty < 0:
        p.error("death_penalty must be finite and nonnegative")
    multi_down_penalty = cfg.get("multi_down_penalty_per_s", 0.0)
    if type(multi_down_penalty) not in (int, float) or not math.isfinite(multi_down_penalty) or multi_down_penalty < 0:
        p.error("multi_down_penalty_per_s must be finite and nonnegative")
    weight = cfg.get("teammate_death_weight", 0.0)
    if type(weight) not in (float, int) or not 0 <= weight <= 1:
        p.error("teammate_death_weight must be in [0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    if args.eval:
        state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if 'joint_actor.weight' in state:
            model = JointPosePolicy(control_hz=int(state.get('control_hz', 1)),
                                    reactive_control=bool(state.get('reactive_control', 0))).to(args.device)
            model.initialize(state)
        elif 'pose_actor.weight' in state:
            version = int(state.get('observation_version', 1))
            saved_profile = OBSERVATION_PROFILES[int(state.get('observation_profile', 1))]
            saved_hz = int(state.get('control_hz', 1))
            model = PosePolicy(optimized=version >= 2, profile=saved_profile, version=version,
                               control_hz=saved_hz, reactive_control=bool(state.get('reactive_control', 0))).to(args.device)
            model.initialize(state)
        else:
            model = TeamPolicy(state["hidden.weight"].shape[1]).to(args.device)
            model.legacy = "local_actor.weight" not in state
            model.load_policy_weights(state)
    else:
        model = (JointPosePolicy(control_hz=control_hz, reactive_control=reactive) if profile == 'central'
                 else PosePolicy(profile=profile, control_hz=control_hz, reactive_control=reactive)).to(args.device)
        if args.init_checkpoint:
            state = torch.load(args.init_checkpoint, map_location=args.device, weights_only=True)
            model.initialize(state)
    if isinstance(model, PosePolicy) and args.eval_mode not in ('all', 'greedy', 'sample'):
        p.error('Pose evaluation supports all, greedy or sample')
    print(torch.cuda.get_device_name() if args.device == "cuda" else "CPU", flush=True)
    if isinstance(model, PosePolicy):
        low_level = 'reactive' if bool(model.reactive_control) else 'target'
        architecture = (f'inputs/team={model.joint_hidden.in_features} outputs/team=6 critic=team' if model.centralized
                        else f'inputs/drone={model.local_hidden.in_features}')
        print(f'Observation version={model.version} {architecture} '
              f'control_hz={int(model.control_hz)} low_level={low_level}', flush=True)
    preview = None
    if not (args.eval or args.no_preview):
        preview = preview_server(args.port, args.checkpoint.with_suffix(".json"), bug_count)
        thread = Thread(target=preview.serve_forever, daemon=True)
        thread.start()
    try:
        print(f"CPU sampler: up to {cfg['workers']} workers", flush=True)
        optimized = isinstance(model, PosePolicy) and model.optimized
        abilities = isinstance(model, PosePolicy) and model.version >= 4
        hz = int(model.control_hz) if isinstance(model, PosePolicy) else 1
        reactive = isinstance(model, PosePolicy) and bool(model.reactive_control)
        with Games(cfg["workers"], bug_count, optimized=optimized, abilities=abilities,
                   control_hz=hz, reactive_control=reactive,
                   formation=isinstance(model, PosePolicy) and model.version >= 6,
                   central=getattr(model, 'centralized', False)) as games:
            if not args.eval:
                train(model, games, cfg, args.device, args.checkpoint)
            evaluate(model.eval(), games, cfg, args.device, args.eval_mode)
    finally:
        if preview is not None:
            preview.shutdown()
            thread.join()
            preview.server_close()
    if args.simulate:
        watch(args.port, args.checkpoint.with_suffix(".json"), bug_count)


if __name__ == "__main__":
    main()
