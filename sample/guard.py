"""Reactive guard benchmark. Prepare with NumPy, train with MuJoCo Warp and PyTorch."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack, redirect_stdout
from importlib.metadata import version
from pathlib import Path

WIDTH = 512
OBS = 20
ACTIONS = 6
HORIZON = 16
EPOCHS = 4
BATCH = 2048
WEIGHTS = "initial.f32"
FILES = ("guard.xml", "guard.py", "guard-requirements.txt", WEIGHTS)
LAYERS = tuple((fan_in, fan_out) for output in (ACTIONS, 1)
               for fan_in, fan_out in ((OBS, WIDTH), (WIDTH, WIDTH), (WIDTH, output)))
PARAMETERS = sum((n + 1) * m for n, m in LAYERS)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root: Path) -> dict[str, str]:
    import numpy as np

    root.mkdir(parents=True, exist_ok=True)
    for name in FILES[:-1]:
        shutil.copyfile(Path(__file__).with_name(name), root / name)
    rng = np.random.default_rng(42)
    with (root / WEIGHTS).open("wb") as fp:
        for n, m in LAYERS:
            scale = 0.01 if m == ACTIONS else 1.0
            (rng.standard_normal((m, n), dtype=np.float32) * (scale / math.sqrt(n))).astype("<f4").tofile(fp)
            np.zeros(m, dtype="<f4").tofile(fp)
    digests = {name: sha256(root / name) for name in FILES}
    (root / "manifest.json").write_text(json.dumps(digests, sort_keys=True))
    return digests


def verify(root: Path) -> dict[str, str]:
    expected = json.loads((root / "manifest.json").read_text())
    if (root / WEIGHTS).stat().st_size != PARAMETERS * 4 or expected != {
        name: sha256(root / name) for name in FILES
    }:
        raise ValueError("Guard benchmark input mismatch")
    return expected


def module_stats(log: str) -> dict:
    # Warp's diagnostic output includes both freshly compiled and disk-cached modules.
    rows = re.findall(r"Module .*? load on device .*? took ([0-9.]+) ms\s+\((compiled|cached)\)", log)
    stats = {}
    for kind in ("compiled", "cached"):
        times = [float(ms) for ms, status in rows if status == kind]
        stats[kind] = {"count": len(times), "load_s": sum(times) / 1000}
    return stats


def cpu_model():
    try:
        with Path("/proc/cpuinfo").open(errors="replace") as info:
            for line in info:
                key, _, value = line.partition(":")
                if key.strip() == "model name":
                    return value.strip()[:160]
    except OSError:
        pass
    return None


def process_reads():
    try:
        counters = Path("/proc/self/io").read_text()
        return {key: int(value) for key, value in re.findall(r"^(read_bytes|rchar): +(\d+)$", counters, re.M)}
    except (OSError, ValueError):
        return {}


def cuda_metadata(torch, wp):
    """Distinguish the installed driver from the CUDA builds of Torch and Warp."""
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip().partition("\n")[0] or None
    except (OSError, subprocess.SubprocessError):
        driver = None
    return {
        "driver_release": driver, "driver_cuda_api": wp.get_cuda_driver_version(),
        "torch_cuda": torch.version.cuda, "warp_cuda_toolkit": wp.get_cuda_toolkit_version(),
        "warp_package": version("warp-lang"), "warp_default_format": wp.get_device().get_cuda_output_format(),
        "compute_capability": torch.cuda.get_device_capability(0),
    }


def train(args, started: float) -> dict:
    inputs = verify(args.data)
    import mujoco
    import mujoco_warp as mjw
    import torch
    import warp as wp

    if args.warp_seed:
        wp.config.cuda_output = args.warp_seed
    imported = time.perf_counter()
    torch.manual_seed(42)
    if args.device == "cpu":
        torch.set_num_threads(1)
        name, device_id = "CPU", "cpu"
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required. Use --device cpu only for a local functional test.")
        props = torch.cuda.get_device_properties(0)
        name = props.name
        device_id = hashlib.sha256(str(props.uuid).encode()).hexdigest()[:16]
    torch_ready = time.perf_counter()
    wp.init()
    warp_ready = time.perf_counter()
    if args.warp_seed:
        if torch.cuda.get_device_capability(0) != (12, 0):
            raise RuntimeError("The precompiled guard image requires an SM 120 device")
        if args.warp_seed == "ptx" and wp.get_cuda_driver_version() < wp.get_cuda_toolkit_version():
            raise RuntimeError("The Warp toolkit is newer than the driver's CUDA API. Use the CUBIN seed.")
    with ExitStack() as stack:
        stack.enter_context(wp.ScopedDevice(args.device))
        if args.device != "cpu":
            # Capture on a non-default stream and share that stream for all zero-copy tensor views.
            stream = torch.cuda.Stream()
            stack.enter_context(torch.cuda.stream(stream))
            stack.enter_context(wp.ScopedStream(wp.stream_from_torch(stream)))
        model = mujoco.MjModel.from_xml_path(str(args.data / "guard.xml"))
        if (model.nq, model.nv, model.nu) != (9, 9, 9):
            raise ValueError("Expected two three-axis arms and a sliding jab")
        n = args.worlds
        timings = {"imports_s": imported - started, "torch_device_init_s": torch_ready - imported,
                   "warp_init_s": warp_ready - torch_ready}
        log = io.StringIO()
        with redirect_stdout(log):
            m = mjw.put_model(model)
            d = mjw.make_data(model, nworld=n, nconmax=8, njmax=32)
            wp.synchronize_device()
            ready = time.perf_counter()
            mjw.step(m, d)
            wp.synchronize_device()
            first_physics = time.perf_counter()
            capture = None
            if args.device != "cpu" and not args.no_graph:
                with wp.ScopedCapture() as capture:
                    mjw.step(m, d)
            wp.synchronize_device()
        timings.update(physics_setup_s=ready - imported, first_physics_s=first_physics - ready,
                       physics_ready_s=first_physics - started, capture_s=time.perf_counter() - first_physics)
        modules = module_stats(log.getvalue())
        if not any(r["count"] for r in modules.values()):
            print(log.getvalue(), flush=True)
        print(json.dumps({"warp_modules": modules, **timings}), flush=True)
        q, v, ctrl, contacts = (wp.to_torch(x) for x in (d.qpos, d.qvel, d.ctrl, d.nacon))
        overflow = wp.to_torch(d.overflow)
        device = q.device
        pairs = wp.to_torch(d.contact.geom)
        slots = torch.arange(len(pairs), device=device)
        head = model.geom("head").id
        hits = torch.zeros((), device=device, dtype=torch.long)
        nn = torch.nn

        def net(output):
            return nn.Sequential(nn.Linear(OBS, WIDTH), nn.ELU(), nn.Linear(WIDTH, WIDTH),
                                 nn.ELU(), nn.Linear(WIDTH, output)).to(device)

        actor, critic = net(ACTIONS), net(1)
        params = [*actor.parameters(), *critic.parameters()]
        initial = torch.from_file(str(args.data / WEIGHTS), size=PARAMETERS, dtype=torch.float32).to(device)
        nn.utils.vector_to_parameters(initial.clone(), params)
        optimizer = torch.optim.Adam(params, lr=args.learning_rate, eps=1e-5)
        # Worlds run continuously, with two alternating punches per 1.6-second cycle.
        phase = torch.arange(n, device=device, dtype=torch.float32) * (2 * math.pi / n)
        bias = torch.tensor([0.34, -0.21, 0.05] * 2, device=device)
        noise_std = 0.35

        def observe():
            return torch.cat((q, v * 0.1, phase.sin()[:, None], phase.cos()[:, None]), dim=1)

        def log_prob(action, mean):
            # The fixed Gaussian normalization cancels in the PPO likelihood ratio.
            return -0.5 * ((action - mean) / noise_std).square().sum(-1)

        @torch.no_grad()
        def rollout():
            trajectory = []
            num_contacts = torch.zeros((), device=device, dtype=torch.long)
            for _ in range(HORIZON):
                obs = observe()
                mean = actor(obs)
                raw = mean + torch.randn_like(mean) * noise_std
                ctrl[:, :6] = bias + 0.45 * raw.tanh()
                ctrl[:, 6] = -0.91 * (2 * phase).cos().clamp_min(0).square()
                ctrl[:, 7] = 0.08 * phase.cos()
                ctrl[:, 8] = 0.055 * phase.sin()
                if capture is None:
                    mjw.step(m, d)
                else:
                    wp.capture_launch(capture.graph)
                phase.add_(2 * math.pi / 160).remainder_(2 * math.pi)
                num_contacts.add_(contacts[0])
                # All pairs involve the jab. Only the first nacon slots are valid this step.
                hits.add_(((slots < contacts[0]) & ((pairs[:, 0] == head) | (pairs[:, 1] == head))).sum())
                # Penalize the glove approaching the head, along with arm motion and effort.
                distance = ((q[:, 6] + 0.86).square() + q[:, 7:].square().sum(1)).sqrt()
                reward = -(0.40 - distance).relu() * 5 - 0.001 * v[:, :6].square().mean(1)
                reward -= 0.01 * raw.tanh().square().mean(1)
                trajectory.append((obs, raw, log_prob(raw, mean), critic(obs).squeeze(1), reward))
            states, actions, old_probs, values, rewards = (torch.stack(t) for t in zip(*trajectory, strict=True))
            # Generalized advantage estimation with bootstrap across rollout boundaries.
            following = critic(observe()).squeeze(1)
            advantages = torch.empty_like(rewards)
            carry = 0.0
            for t in reversed(range(HORIZON)):
                delta = rewards[t] + 0.99 * following - values[t]
                carry = delta + 0.99 * 0.95 * carry
                advantages[t] = carry
                following = values[t]
            targets = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
            return (states.flatten(0, 1), actions.flatten(0, 1), old_probs.flatten(),
                    advantages.flatten(), targets.flatten(), rewards.mean(), num_contacts)

        phases = ("rollout", "minibatch", "forward", "backward", "clip", "optimizer")
        events = {phase: torch.cuda.Event(enable_timing=True) for phase in ("start", *phases)
                  if args.device != "cpu"}
        host = {}

        def mark(phase):
            if events:
                events[phase].record()
            host[phase] = time.perf_counter()

        wp.synchronize_device()
        io_before = process_reads()
        cpu_before = time.process_time()
        first = time.perf_counter()
        if events:
            events["start"].record()
        host["start"] = first
        print("DORBIT_FIRST_STEP", flush=True)
        total_contacts = updates = iterations = 0
        samples = n * HORIZON
        while True:
            states, actions, old_probs, adv, targets, reward, count = rollout()
            if not iterations:
                if events:
                    events["rollout"].record()
                wp.synchronize_device()
                host["rollout"] = time.perf_counter()
                timings["first_rollout_s"] = host["rollout"] - first
            for _ in range(EPOCHS):
                for i in torch.randperm(samples, device=device).split(BATCH):
                    if not updates:
                        mark("minibatch")
                    log_ratio = log_prob(actions[i], actor(states[i])) - old_probs[i]
                    ratio = log_ratio.clamp(-20, 20).exp()
                    surrogate = torch.minimum(adv[i] * ratio, adv[i] * ratio.clamp(0.8, 1.2))
                    loss = -surrogate.mean() + 0.5 * (critic(states[i]).squeeze(1) - targets[i]).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    if not updates:
                        mark("forward")
                    loss.backward()
                    if not updates:
                        mark("backward")
                    nn.utils.clip_grad_norm_(params, 0.5)
                    if not updates:
                        mark("clip")
                    optimizer.step()
                    updates += 1
                    if updates == 1:
                        mark("optimizer")
                        wp.synchronize_device()
                        host["sync"] = time.perf_counter()
                        timings["first_update_s"] = host["sync"] - first
                        print("DORBIT_FIRST_STEP_DONE", flush=True)
                        timings["first_update_cpu_s"] = time.process_time() - cpu_before
                        io_after = process_reads()
                        for key in ("read_bytes", "rchar"):
                            timings["first_update_" + key] = (io_after[key] - io_before[key]
                                if key in io_before and key in io_after else None)
                        # Host intervals partition first_update_s. CUDA event intervals
                        # include idle gaps between launches and overlap the host times.
                        timings["first_update_host_s"] = {
                            end: host[end] - host[begin] for begin, end in zip(("start", *phases), (*phases, "sync"))
                        }
                        timings["first_update_cuda_s"] = {
                            end: events[begin].elapsed_time(events[end]) / 1000
                            for begin, end in zip(("start", *phases[:-1]), phases, strict=True)
                        } if events else None
                        if torch.equal(params[0].flatten(), initial[:params[0].numel()]):
                            raise RuntimeError("No policy update")
            if not torch.isfinite(torch.stack([loss.detach(), reward, q.abs().max(), v.abs().max()])).all().item():
                raise RuntimeError("Non-finite physics or PPO state")
            if overflow.any().item():
                raise RuntimeError(f"MuJoCo Warp physics overflow flags: {overflow.unique().tolist()}")
            total_contacts += count.item()
            iterations += 1
            elapsed = time.perf_counter() - first
            if iterations == 1:
                timings["first_iteration_s"] = elapsed
            done = iterations >= args.iterations if args.iterations else elapsed >= args.seconds
            if done:
                break

        final = nn.utils.parameters_to_vector(params).detach().cpu()
        if not torch.isfinite(final).all() or torch.equal(final, initial.cpu()):
            raise RuntimeError("Invalid final policy")
        task = int(os.environ.get("DORBIT_TASK_INDEX", "0"))
        path = args.output / f"policy-{task}.f32"
        final.numpy().astype("<f4", copy=False).tofile(path)
        return {
            "task": task, "device": device_id, "gpu": name, "backend": args.device, "cpu_model": cpu_model(),
            "warp_seed": args.warp_seed,
            "cuda_environment": cuda_metadata(torch, wp) if args.device != "cpu" else None,
            "torch": torch.__version__, "cuda": torch.version.cuda, "warp": wp.__version__,
            "mujoco": mujoco.__version__, "mujoco_warp": mjw.__version__, "graph": capture is not None,
            "sha256": inputs, "policy_sha256": sha256(path), "parameters": PARAMETERS, "worlds": n,
            "horizon": HORIZON, "epochs": EPOCHS, "minibatch": min(BATCH, samples), "updates": updates,
            "learning_rate": args.learning_rate, "iterations": iterations, "steps": samples * iterations,
            "steps_per_s": samples * iterations / elapsed, "contacts": total_contacts,
            "head_contacts": hits.item(), "arm_contacts": total_contacts - hits.item(),
            "steady_steps_per_s": (samples * (iterations - 1) / (elapsed - timings["first_iteration_s"])
                                   if iterations > 1 else None),
            "last_mean_reward": reward.item(), "last_loss": loss.item(), "step_started_mono": first,
            "startup_s": first - started, "train_s": elapsed, "warp_modules": modules, **timings,
        }


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--warp-seed", choices=("ptx", "cubin"),
                        help="Use a private copy of the guard-sm120 image's precompiled kernels")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--worlds", type=int, default=2048)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--seconds", type=int, default=300)
    limit.add_argument("--iterations", type=int)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.prepare), sort_keys=True))
        return
    if args.warp_seed and args.device == "cpu":
        parser.error("--warp-seed requires CUDA")
    if not 1 <= args.worlds <= 8192 or not 1 <= args.seconds <= 10800 or (
        args.iterations is not None and args.iterations <= 0
    ) or not 0 < args.learning_rate <= 0.01:
        parser.error("Check world count, training limit or learning rate")
    args.output.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        if args.warp_seed:
            cache = stack.enter_context(tempfile.TemporaryDirectory(prefix="guard-warp-"))
            source = Path("/opt/guard-seed") / args.warp_seed
            shutil.copytree(source, cache, dirs_exist_ok=True)
            os.environ["WARP_CACHE_PATH"] = cache
        result = train(args, started)
    summary = json.dumps(result, allow_nan=False, sort_keys=True)
    (args.output / f"metrics-{result['task']}.json").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
