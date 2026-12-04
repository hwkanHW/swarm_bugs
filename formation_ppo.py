"""PPO for a single two-choice formation decision per game second."""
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
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "checkpoints" / "hunters"
TEAM_FEATURES = 28
HUNTER_FEATURES = 42


class Games:
    def __init__(self, workers=1, bug_count=19):
        self.bug_count = bug_count
        self.limit = workers
        self.workers = []
        self.batch_size = 0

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
                ["node", str(ROOT / "formation_worker.cjs"), str(self.bug_count)],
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
        if team_features not in (10, 22, TEAM_FEATURES):
            raise ValueError(f"Unsupported team observation size {team_features}")
        self.hidden = nn.Linear(team_features, 32)
        self.actor = nn.Linear(32, 2)
        self.value = nn.Linear(32, 1)
        nn.init.orthogonal_(self.actor.weight, gain=.01)
        nn.init.zeros_(self.actor.bias)

        hunter_features = {10: 5, 22: 16, TEAM_FEATURES: HUNTER_FEATURES}[team_features]
        self.local_hidden = nn.Linear(team_features + hunter_features, 32)
        self.local_actor = nn.Linear(32, 6 if team_features == TEAM_FEATURES else 3)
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
        key = "local_hidden.weight"
        if self.hidden.in_features == TEAM_FEATURES and key in state and state[key].shape[1] == 44:
            # Start with identical predictions, then learn weights for the extra observations.
            extra = self.local_hidden.in_features - state[key].shape[1]
            state = {**state, key: nn.functional.pad(state[key], (0, extra))}
        self.load_state_dict(state, strict=not self.legacy)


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
    obs = games.request(seeds=seeds)["obs"]
    for _ in range(seconds):
        x = torch.tensor(obs, device=device, dtype=torch.float32)
        policy, value = model(x)
        action = policy.sample() if mode == "sample" else policy.logits.argmax(-1)
        if mode in ("original", "split", "group"):
            fixed = {"original": None, "split": 0, "group": 1}
            choices = [fixed[mode]] * len(seeds)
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


def hunter_rewards(kills, deaths, penalty, teammate_weight, multi_down_seconds, multi_down_penalty,
                   combos=0, combo_bonus=0.0, lost_upgrades=0, death_level_weight=0.0):
    weighted_deaths = deaths + death_level_weight * lost_upgrades
    team_cost = weighted_deaths.sum(-1, keepdim=True)
    individual_cost = weighted_deaths + teammate_weight * (team_cost - weighted_deaths)
    shared_reward = kills + combos * combo_bonus - multi_down_penalty * multi_down_seconds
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
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    seconds = cfg["train_seconds"]
    print(f"Training rollout: {cfg['envs']} games x {seconds} game seconds per update", flush=True)
    show_training_progress(0, cfg["updates"])
    for update in range(1, cfg["updates"]+1):
        # Sample independently on paired game seeds to reduce variation from
        # the initial screen and slime layout without changing action probabilities.
        pairs = (cfg["envs"]+1)//2
        start = cfg["seed"] + (update-1)*pairs
        seeds = [start+i//2 for i in range(cfg["envs"])]
        x, acts, logp, values, counts = rollout(model, games, seeds, device, "sample", seconds)
        kills, deaths = counts[..., :1], counts[..., 1:4]
        penalty = cfg.get("death_penalty", 1.0)
        rewards = hunter_rewards(kills, deaths, penalty, cfg.get("teammate_death_weight", 0.0),
                                 counts[..., 4:5], cfg.get("multi_down_penalty_per_s", 0.0),
                                 counts[..., 5:6], cfg.get("formation_combo_bonus", 0.0),
                                 counts[..., 6:9], cfg.get("death_level_weight", 0.0))
        next_value = torch.zeros_like(values[-1])
        gae = torch.zeros_like(next_value)
        advantages = torch.empty_like(values)
        for t in reversed(range(len(rewards))):
            gae = rewards[t]/10 + next_value-values[t] + .85*gae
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
        local_active = x[..., TEAM_FEATURES::HUNTER_FEATURES].flatten(0,1)
        mask = torch.cat((torch.ones_like(local_active[:, :1]), local_active), -1)
        for _ in range(cfg["epochs"]):
            policy, estimate = model(x.flatten(0, 1))
            ratio = (policy.log_prob(acts.flatten(0,1))-logp.flatten(0,1)).exp()
            gain = torch.minimum(ratio*adv, ratio.clamp(1-clip,1+clip)*adv)
            loss = ((-gain - .01*policy.entropy())*mask).sum()/mask.sum() + .5*(returns-estimate).square().mean()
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
        metrics = (f"deaths/10s={mean_deaths:.3f} kills/10s={mean_kills:.2f} "
                   f"combos/10s={mean_combos:.2f}")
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
    modes = ("original", "split", "group", "greedy", "sample") if mode_filter == "all" else (mode_filter,)
    for mode in modes:
        policy_mode = mode in ("greedy", "sample")
        show_support = policy_mode and model.local_actor.out_features == 6
        total = torch.zeros(9, dtype=torch.float64, device=device)
        window = torch.zeros_like(total)
        window_start = 0
        steps = game_steps(model, games, seeds, device, mode, seconds)
        for elapsed, (obs, acts, _, _, counts, next_obs) in enumerate(steps, 1):
            online = obs[..., TEAM_FEATURES::HUNTER_FEATURES].bool()
            eligible = online & (online.sum(-1, keepdim=True) >= 2)
            # Each death removes one online player, each respawn adds one.
            end_online = sum(sum(row[TEAM_FEATURES::HUNTER_FEATURES]) for row in next_obs)
            deaths = counts[:, 1:4].sum()
            window += torch.stack((counts[:, 0].sum(), deaths, counts[:, 5].sum(),
                                   counts[:, 6:9].sum(), counts[:, 4].sum(),
                                   deaths + end_online - online.sum(), acts[:, 0].sum(),
                                   ((acts[:, 1:] >= 3) & eligible).sum(), eligible.sum()))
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
        "/workbench.css": ("text/css; charset=utf-8", source / "workbench.css"),
        "/workbench_bug.js": ("text/javascript; charset=utf-8", source / "workbench_bug.js"),
    }
    assets = {route: (mime, path.read_bytes()) for route, (mime, path) in pages.items()}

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
    p.add_argument("--eval-mode", choices=("all","original","split","group","greedy","sample"), default="all")
    count_options = ("updates", "envs", "train_seconds", "bug_count", "workers", "save_interval", "seed",
                     "eval_rounds", "eval_seconds", "eval_report_every")
    for name in count_options:
        p.add_argument("--"+name.replace("_","-"), type=int)
    p.add_argument("--teammate-death-weight", type=float)
    args = p.parse_args(argv)
    if args.init_checkpoint and (args.eval or args.simulate):
        p.error("--init-checkpoint applies only to training")
    cfg = json.loads(args.config.read_text())
    for name in count_options:
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if args.teammate_death_weight is not None:
        cfg["teammate_death_weight"] = args.teammate_death_weight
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
           ("workers","envs","epochs","updates","train_seconds","save_interval","eval_rounds","eval_seconds","eval_report_every")):
        p.error("counts must be positive integers")
    penalty = cfg.get("death_penalty", 1.0)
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
        model = TeamPolicy(state["hidden.weight"].shape[1]).to(args.device)
        model.legacy = "local_actor.weight" not in state
        model.load_policy_weights(state)
    else:
        model = TeamPolicy().to(args.device)
        if args.init_checkpoint:
            state = torch.load(args.init_checkpoint, map_location=args.device, weights_only=True)
            if state["hidden.weight"].shape != model.hidden.weight.shape:
                p.error("--init-checkpoint requires the current 28-feature team policy")
            model.load_policy_weights(state)
    print(torch.cuda.get_device_name() if args.device == "cuda" else "CPU", flush=True)
    preview = None
    if not (args.eval or args.no_preview):
        preview = preview_server(args.port, args.checkpoint.with_suffix(".json"), bug_count)
        thread = Thread(target=preview.serve_forever, daemon=True)
        thread.start()
    try:
        print(f"CPU sampler: up to {cfg['workers']} workers", flush=True)
        with Games(cfg["workers"], bug_count) as games:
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
