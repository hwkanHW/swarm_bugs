"""Centralized team actor, migration, masking and browser compatibility checks."""
import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import formation_ppo as f


class JointPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cls.old = f.PosePolicy(profile='formation')
        with f.Games(1, 50, formation=True, reactive_control=True) as games:
            cls.old_obs = torch.tensor(games.request(seeds=[7, 8])['obs'])
        with f.Games(1, 50, central=True, reactive_control=True) as games:
            cls.obs = torch.tensor(games.request(seeds=[7, 8])['obs'])

    def migrated(self):
        model = f.JointPosePolicy()
        with contextlib.redirect_stdout(io.StringIO()):
            model.initialize(self.old.state_dict())
        return model

    def test_shared_observation_once(self):
        self.assertEqual(self.obs.shape, (2, 96))
        local = self.old_obs[:, 34:133]
        torch.testing.assert_close(self.obs, torch.cat((local[:, :18], local[:, 21:]), -1))
        torch.testing.assert_close(self.obs[:, 26:90].sum(-1), self.old_obs[:, 1])

    def test_migration_preserves_actor_and_initial_value(self):
        model = self.migrated()
        old_policy, old_value = self.old(self.old_obs)
        policy, value = model(self.obs)
        self.assertEqual(policy.mean.shape, (2, 6))
        self.assertEqual(value.shape, (2,))
        torch.testing.assert_close(policy.mean, old_policy.mean.flatten(-2))
        torch.testing.assert_close(value, old_value.mean(-1))
        torch.testing.assert_close(model.joint_log_std, self.old.pose_log_std.repeat(3))
        action = policy.sample()
        torch.testing.assert_close(policy.log_prob(action), old_policy.log_prob(action.reshape(2, 3, 2)).sum(-1))
        torch.testing.assert_close(model.targets(action, self.obs), self.old.targets(action.reshape(2, 3, 2), self.old_obs))

    def test_offline_actions_are_excluded(self):
        model = self.migrated()
        obs = self.obs.clone(); obs[0, 6:12] = 0; obs[1, :18] = 0
        policy, value = model(obs)
        action = policy.sample(); changed = action.clone()
        changed[0, 2:4] += 100; changed[1] += 100
        torch.testing.assert_close(policy.log_prob(action), policy.log_prob(changed))
        self.assertEqual(policy.log_prob(action)[1].item(), 0)
        self.assertEqual(policy.entropy()[1].item(), 0)
        target = model.targets(action, obs)
        torch.testing.assert_close(target[0, 1], torch.zeros(2))
        torch.testing.assert_close(target[1], torch.zeros(3, 2))
        self.assertTrue(torch.isfinite(value).all())

    def test_all_outputs_can_learn_cross_role_connections(self):
        model = self.migrated()
        policy, value = model(self.obs)
        (-policy.log_prob(policy.sample()).mean()+value.square().mean()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertGreater(model.joint_actor.weight.grad[:2, 32:].abs().sum().item(), 0)
        self.assertEqual(model.joint_hidden.in_features, 96)
        self.assertEqual(model.joint_actor.out_features, 6)

    def test_team_reward_counted_once(self):
        model = self.migrated()
        x = self.obs.unsqueeze(0).repeat(2, 1, 1)
        with torch.no_grad():
            policy, value = model(x); action = policy.sample(); logp = policy.log_prob(action)
        counts = torch.zeros(2, 2, 9); counts[..., 0] = 1
        cfg = json.loads((f.ROOT/'formation_config.json').read_text())
        cfg.update(updates=1, envs=2, train_seconds=2, epochs=1,
                   kill_rate_reward_weight=0., kill_rate_shortfall_penalty_weight=0.)
        output = io.StringIO()
        with patch.object(f, 'rollout', return_value=(x, action, logp, value, counts)), patch.object(f, 'save'), contextlib.redirect_stdout(output):
            f.train(model, type('Games', (), {'control_hz':1})(), cfg, 'cpu', Path('/tmp/unused-joint-test.pt'))
        self.assertIn('reward/10s=+10.00', output.getvalue())

    def test_serialization_and_browser(self):
        model = self.migrated(); model.control_hz.fill_(5)
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/'joint.pt'; f.save(model, file)
            clone = f.JointPosePolicy(control_hz=5)
            clone.initialize(torch.load(file, map_location='cpu', weights_only=True))
            torch.testing.assert_close(model(self.obs)[0].mean, clone(self.obs)[0].mean)
            weights = json.loads(file.with_suffix('.json').read_text())
            self.assertNotIn('joint_value.weight', weights)
            script = (f.ROOT/'web/formation_view.js').read_text()
            js = '''const vm=require('node:vm');
const context={window:{teamPolicyWeights:WEIGHTS},crypto:{getRandomValues:a=>{a.fill(2147483648);return a;}}};
vm.runInNewContext(SCRIPT,context);
if(context.window.wbFormation.observationVersion!==5 || context.window.wbFormation.controlHz!==5)throw Error('Wrong metadata');
console.log(JSON.stringify(context.window.wbFormation.choose(OBS)));'''
            obs = self.obs[:1].clone(); obs[:, 6:12] = 0
            js = js.replace('WEIGHTS', json.dumps(weights)).replace('SCRIPT', json.dumps(script)).replace('OBS', json.dumps(obs[0].tolist()))
            result = json.loads(subprocess.check_output(['node'], input=js.encode()))
            policy, _ = model(obs)
            q = (2147483648+.5)/4294967296
            z = math.sqrt(-2*math.log(q))*math.cos(2*math.pi*q)
            expected = model.targets(policy.mean+policy.base_dist.scale*z, obs)
            torch.testing.assert_close(torch.tensor(result['poses']), expected[0])

    def test_real_rollout(self):
        model = self.migrated()
        for hz in (1, 5):
            model.control_hz.fill_(hz)
            with f.Games(2, 50, central=True, control_hz=hz, reactive_control=True) as games:
                data = f.rollout(model, games, [7, 8], 'cpu', 'sample', 3)
                self.assertEqual(data[0].shape, (3*hz, 2, 96))
                self.assertEqual(data[1].shape, (3*hz, 2, 6))
                self.assertEqual(data[2].shape, (3*hz, 2))
                self.assertEqual(data[3].shape, (3*hz, 2))
                self.assertTrue(all(torch.isfinite(t).all() for t in data))


if __name__ == '__main__':
    unittest.main()
