import collections
import csv
import dataclasses
import datetime
import itertools
import logging
import math
import os
import pathlib
import sys
import types
from typing import Dict, List, Optional, Tuple

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import matplotlib.pyplot as plt
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import torch
import tqdm
import tyro

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    max_tasks: Optional[int] = None  # If set, only evaluate the first N tasks in the suite
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Image degradation / PSNR sweep parameters
    #################################################################################################################
    psnr_db: Optional[float] = None  # If set, add Gaussian noise to images to target this PSNR (in dB)
    psnr_sweep_db: Tuple[float, ...] = ()  # If non-empty, run eval for each PSNR value and generate report files
    state_snr_sweep_db: Tuple[float, ...] = ()  # If non-empty, run eval for each state SNR value and generate report files
    psnr_report_dir: str = "data/libero/psnr_reports"  # Output path for PSNR sweep reports
    psnr_noise_seed: int = 123  # Seed for image noise generation
    state_snr_db: Optional[float] = None  # If set, add Gaussian noise to state vectors to target this SNR (in dB)

    #################################################################################################################
    # Swin-JSCC image transmission parameters
    #################################################################################################################
    use_swin_jscc: bool = False  # If true, run image -> Swin-JSCC encoder -> channel -> decoder before policy
    swin_jscc_repo_path: str = "/home/hzy/swinjscc"  # Path to Swin-JSCC repository root
    swin_jscc_checkpoint_path: Optional[str] = None  # Path to Swin-JSCC model checkpoint (.pth/.pt)
    swin_jscc_model: str = "SwinJSCC_w/o_SAandRA"
    swin_jscc_model_size: str = "base"
    swin_jscc_channel_type: str = "awgn"
    swin_jscc_rate_c: int = 96
    swin_jscc_snr_db: float = 10.0  # Default channel SNR used by Swin-JSCC
    swin_jscc_snr_sweep_db: Tuple[float, ...] = ()  # Optional SNR sweep for Swin-JSCC channel
    swin_jscc_device: str = "cuda:0"
    swin_jscc_apply_to_wrist: bool = True  # If true, wrist image also passes through Swin-JSCC

    #################################################################################################################
    # Communication channel simulation parameters
    #################################################################################################################
    comm_seed: int = 321  # Seed for communication delay / jitter / drop simulation
    obs_comm_delay_steps: int = 0  # Fixed observation-channel delay in control steps
    obs_comm_jitter_steps: int = 0  # Additional random observation delay sampled from [0, jitter]
    obs_comm_drop_prob: float = 0.0  # Observation packet drop probability
    obs_comm_delay_sweep_steps: Tuple[int, ...] = ()  # Sweep values for observation-channel delay (steps)
    obs_comm_drop_sweep_probs: Tuple[float, ...] = ()  # Sweep values for observation-channel drop probability
    act_comm_delay_steps: int = 0  # Fixed action-channel delay in control steps
    act_comm_jitter_steps: int = 0  # Additional random action delay sampled from [0, jitter]
    act_comm_drop_prob: float = 0.0  # Action packet drop probability
    act_comm_delay_sweep_steps: Tuple[int, ...] = ()  # Sweep values for action-channel delay (steps)
    act_comm_drop_sweep_probs: Tuple[float, ...] = ()  # Sweep values for action-channel drop probability
    hold_last_action_on_miss: bool = True  # If no action packet arrives, hold previous action instead of dummy action

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "data/libero/videos"  # Path to save videos
    run_timestamp: Optional[str] = None  # Internal: run-level timestamp prefix for result files

    seed: int = 7  # Random Seed (for reproducibility)


class _ObservationChannel:
    def __init__(
        self,
        delay_steps: int,
        jitter_steps: int,
        drop_prob: float,
        rng: np.random.Generator,
    ) -> None:
        self._delay_steps = delay_steps
        self._jitter_steps = jitter_steps
        self._drop_prob = drop_prob
        self._rng = rng
        self._queue = collections.deque()
        self._latest = None

    def _sample_delay(self) -> int:
        if self._jitter_steps <= 0:
            return self._delay_steps
        return self._delay_steps + int(self._rng.integers(0, self._jitter_steps + 1))

    def send(self, step: int, payload: Dict[str, object]) -> None:
        if self._drop_prob > 0.0 and self._rng.random() < self._drop_prob:
            return
        self._queue.append((step + self._sample_delay(), payload))

    def latest(self, step: int) -> Optional[Dict[str, object]]:
        while self._queue and self._queue[0][0] <= step:
            _, payload = self._queue.popleft()
            self._latest = payload
        return self._latest


class _ActionChannel:
    def __init__(
        self,
        delay_steps: int,
        jitter_steps: int,
        drop_prob: float,
        rng: np.random.Generator,
    ) -> None:
        self._delay_steps = delay_steps
        self._jitter_steps = jitter_steps
        self._drop_prob = drop_prob
        self._rng = rng
        self._queue = collections.deque()
        self.last_delivered_action = None

    def _sample_delay(self) -> int:
        if self._jitter_steps <= 0:
            return self._delay_steps
        return self._delay_steps + int(self._rng.integers(0, self._jitter_steps + 1))

    def send(self, step: int, action: np.ndarray) -> None:
        if self._drop_prob > 0.0 and self._rng.random() < self._drop_prob:
            return
        self._queue.append((step + self._sample_delay(), action))

    def pop(self, step: int) -> Optional[np.ndarray]:
        if not self._queue or self._queue[0][0] > step:
            return None
        _, action = self._queue.popleft()
        self.last_delivered_action = action
        return action


def _validate_channel_args(args: Args) -> None:
    for name, value in (
        ("obs_comm_delay_steps", args.obs_comm_delay_steps),
        ("obs_comm_jitter_steps", args.obs_comm_jitter_steps),
        ("act_comm_delay_steps", args.act_comm_delay_steps),
        ("act_comm_jitter_steps", args.act_comm_jitter_steps),
    ):
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")

    for name, value in (
        ("obs_comm_drop_prob", args.obs_comm_drop_prob),
        ("act_comm_drop_prob", args.act_comm_drop_prob),
    ):
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")

    for name, values in (
        ("obs_comm_delay_sweep_steps", args.obs_comm_delay_sweep_steps),
        ("act_comm_delay_sweep_steps", args.act_comm_delay_sweep_steps),
    ):
        for value in values:
            if int(value) < 0:
                raise ValueError(f"{name} entries must be >= 0, got {value}")

    for name, values in (
        ("obs_comm_drop_sweep_probs", args.obs_comm_drop_sweep_probs),
        ("act_comm_drop_sweep_probs", args.act_comm_drop_sweep_probs),
    ):
        for value in values:
            if float(value) < 0.0 or float(value) > 1.0:
                raise ValueError(f"{name} entries must be in [0, 1], got {value}")

    if args.use_swin_jscc:
        repo_path = pathlib.Path(args.swin_jscc_repo_path)
        if not repo_path.exists():
            raise ValueError(f"swin_jscc_repo_path does not exist: {repo_path}")
        if args.swin_jscc_checkpoint_path is None:
            raise ValueError("swin_jscc_checkpoint_path is required when use_swin_jscc=True")
        ckpt_path = pathlib.Path(args.swin_jscc_checkpoint_path)
        if not ckpt_path.exists():
            raise ValueError(f"swin_jscc_checkpoint_path does not exist: {ckpt_path}")
        if args.swin_jscc_rate_c <= 0:
            raise ValueError(f"swin_jscc_rate_c must be > 0, got {args.swin_jscc_rate_c}")


def eval_libero(args: Args) -> None:
    _validate_channel_args(args)

    if args.run_timestamp is None:
        args = dataclasses.replace(args, run_timestamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))

    if args.use_swin_jscc:
        args = dataclasses.replace(args, psnr_report_dir="data/libero/swin-jscc-reports")

    jscc_codec = _SwinJsccCodec(args) if args.use_swin_jscc else None

    has_noise_sweep = bool(args.psnr_sweep_db or args.state_snr_sweep_db or args.swin_jscc_snr_sweep_db)
    has_comm_sweep = bool(
        args.obs_comm_delay_sweep_steps
        or args.obs_comm_drop_sweep_probs
        or args.act_comm_delay_sweep_steps
        or args.act_comm_drop_sweep_probs
    )

    psnr_values = [float(x) for x in args.psnr_sweep_db] if args.psnr_sweep_db else [args.psnr_db]
    state_snr_values = [float(x) for x in args.state_snr_sweep_db] if args.state_snr_sweep_db else [args.state_snr_db]
    jscc_snr_values = (
        [float(x) for x in args.swin_jscc_snr_sweep_db]
        if args.swin_jscc_snr_sweep_db
        else [float(args.swin_jscc_snr_db)]
    )
    obs_delay_values = (
        [int(x) for x in args.obs_comm_delay_sweep_steps]
        if args.obs_comm_delay_sweep_steps
        else [int(args.obs_comm_delay_steps)]
    )
    obs_drop_values = (
        [float(x) for x in args.obs_comm_drop_sweep_probs]
        if args.obs_comm_drop_sweep_probs
        else [float(args.obs_comm_drop_prob)]
    )
    act_delay_values = (
        [int(x) for x in args.act_comm_delay_sweep_steps]
        if args.act_comm_delay_sweep_steps
        else [int(args.act_comm_delay_steps)]
    )
    act_drop_values = (
        [float(x) for x in args.act_comm_drop_sweep_probs]
        if args.act_comm_drop_sweep_probs
        else [float(args.act_comm_drop_prob)]
    )

    sweep_points = list(
        itertools.product(
            psnr_values,
            state_snr_values,
            jscc_snr_values,
            obs_delay_values,
            obs_drop_values,
            act_delay_values,
            act_drop_values,
        )
    )

    run_as_sweep = (has_noise_sweep or has_comm_sweep) and len(sweep_points) >= 1
    if run_as_sweep:
        sweep_results = []
        sweep_iter = tqdm.tqdm(sweep_points, desc="Sweep")
        for (
            psnr_db,
            state_snr_db,
            jscc_snr_db,
            obs_comm_delay_steps,
            obs_comm_drop_prob,
            act_comm_delay_steps,
            act_comm_drop_prob,
        ) in sweep_iter:
            sweep_iter.set_description(f"Sweep (JSCC SNR={jscc_snr_db:.1f} dB)")
            psnr_label = "none" if psnr_db is None else f"{psnr_db:.2f}"
            state_label = "none" if state_snr_db is None else f"{state_snr_db:.2f}"
            logging.info(
                "Running sweep evaluation with "
                f"image PSNR={psnr_label} dB, "
                f"state SNR={state_label} dB, "
                f"Swin-JSCC SNR={jscc_snr_db:.2f} dB, "
                f"obs delay={obs_comm_delay_steps}, obs drop={obs_comm_drop_prob:.3f}, "
                f"act delay={act_comm_delay_steps}, act drop={act_comm_drop_prob:.3f}"
            )
            result = _eval_libero_once(
                args,
                psnr_db=psnr_db,
                state_snr_db=state_snr_db,
                jscc_codec=jscc_codec,
                jscc_snr_db=jscc_snr_db,
                obs_comm_delay_steps=obs_comm_delay_steps,
                obs_comm_drop_prob=obs_comm_drop_prob,
                act_comm_delay_steps=act_comm_delay_steps,
                act_comm_drop_prob=act_comm_drop_prob,
                write_videos=False,
            )
            sweep_results.append(result)

        if has_noise_sweep:
            _write_noise_report(args, sweep_results)
        if has_comm_sweep:
            _write_comm_report(args, sweep_results)
        return

    _eval_libero_once(
        args,
        psnr_db=args.psnr_db,
        state_snr_db=args.state_snr_db,
        jscc_codec=jscc_codec,
        jscc_snr_db=float(args.swin_jscc_snr_db),
        obs_comm_delay_steps=int(args.obs_comm_delay_steps),
        obs_comm_drop_prob=float(args.obs_comm_drop_prob),
        act_comm_delay_steps=int(args.act_comm_delay_steps),
        act_comm_drop_prob=float(args.act_comm_drop_prob),
        write_videos=True,
    )


def _eval_libero_once(
    args: Args,
    psnr_db: Optional[float],
    state_snr_db: Optional[float],
    jscc_codec: Optional["_SwinJsccCodec"],
    jscc_snr_db: float,
    obs_comm_delay_steps: int,
    obs_comm_drop_prob: float,
    act_comm_delay_steps: int,
    act_comm_drop_prob: float,
    write_videos: bool,
) -> Dict[str, float]:
    # Set random seed for deterministic task sampling and environment behavior.
    np.random.seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    if args.max_tasks is not None:
        num_tasks_in_suite = min(num_tasks_in_suite, args.max_tasks)
    logging.info(f"Task suite: {args.task_suite_name}")

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    noise_rng = np.random.default_rng(args.psnr_noise_seed)

    if jscc_codec is not None:
        task_pbar_desc = f"Tasks (JSCC SNR={jscc_snr_db:.1f} dB)"
    elif psnr_db is not None:
        task_pbar_desc = f"Tasks (Image PSNR={psnr_db:.1f} dB)"
    else:
        task_pbar_desc = "Tasks"

    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(range(num_tasks_in_suite), desc=task_pbar_desc):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        task_episodes, task_successes = 0, 0
        episode_desc = f"Trials t{task_id + 1}/{num_tasks_in_suite}"
        if jscc_codec is not None:
            episode_desc += f" SNR={jscc_snr_db:.1f}dB"
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task), desc=episode_desc):
            snr_context_parts = []
            if jscc_codec is not None:
                snr_context_parts.append(f"JSCC SNR={jscc_snr_db:.1f}dB")
            if psnr_db is not None:
                snr_context_parts.append(f"Image PSNR={psnr_db:.1f}dB")
            if state_snr_db is not None:
                snr_context_parts.append(f"State SNR={state_snr_db:.1f}dB")
            snr_context = f" [{' | '.join(snr_context_parts)}]" if snr_context_parts else ""

            logging.info(f"\nTask: {task_description}{snr_context}")
            env.reset()
            action_plan = collections.deque()
            obs = env.set_init_state(initial_states[episode_idx])
            episode_rng = np.random.default_rng(
                args.comm_seed + (task_id * args.num_trials_per_task) + episode_idx
            )
            obs_channel = _ObservationChannel(
                delay_steps=obs_comm_delay_steps,
                jitter_steps=args.obs_comm_jitter_steps,
                drop_prob=obs_comm_drop_prob,
                rng=episode_rng,
            )
            action_channel = _ActionChannel(
                delay_steps=act_comm_delay_steps,
                jitter_steps=args.act_comm_jitter_steps,
                drop_prob=act_comm_drop_prob,
                rng=episode_rng,
            )

            t = 0
            done = False
            replay_images = []

            logging.info(f"Starting episode {task_episodes + 1}...{snr_context}")
            while t < max_steps + args.num_steps_wait:
                try:
                    # Wait for the scene to stabilize after reset.
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    # Rotate 180 degrees to match train preprocessing.
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    if jscc_codec is not None:
                        img = jscc_codec.transmit(img, jscc_snr_db)
                        if args.swin_jscc_apply_to_wrist:
                            wrist_img = jscc_codec.transmit(wrist_img, jscc_snr_db)

                    if psnr_db is not None:
                        img = _add_awgn_to_target_psnr(img, psnr_db, noise_rng)
                        wrist_img = _add_awgn_to_target_psnr(wrist_img, psnr_db, noise_rng)

                    replay_images.append(img)

                    state = np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            _quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    )
                    if state_snr_db is not None:
                        state = _add_awgn_to_target_snr(state, state_snr_db, noise_rng)

                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist_img,
                        "observation/state": state,
                        "prompt": str(task_description),
                    }

                    # Simulate observation channel by delaying / dropping packets before policy inference.
                    obs_channel.send(t, element)
                    policy_input = obs_channel.latest(t)

                    if not action_plan and policy_input is not None:
                        action_chunk = client.infer(policy_input)["actions"]
                        assert (
                            len(action_chunk) >= args.replan_steps
                        ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        action_plan.extend(action_chunk[: args.replan_steps])

                    if action_plan:
                        planned_action = np.asarray(action_plan.popleft(), dtype=np.float32)
                    elif args.hold_last_action_on_miss and action_channel.last_delivered_action is not None:
                        planned_action = action_channel.last_delivered_action
                    else:
                        planned_action = np.asarray(LIBERO_DUMMY_ACTION, dtype=np.float32)

                    # Simulate action channel by delaying / dropping outgoing actions.
                    action_channel.send(t, planned_action)
                    action_to_execute = action_channel.pop(t)
                    if action_to_execute is None:
                        if args.hold_last_action_on_miss and action_channel.last_delivered_action is not None:
                            action_to_execute = action_channel.last_delivered_action
                        else:
                            action_to_execute = np.asarray(LIBERO_DUMMY_ACTION, dtype=np.float32)

                    obs, reward, done, info = env.step(action_to_execute.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    logging.error(f"Caught exception: {e}")
                    break

            task_episodes += 1
            total_episodes += 1

            if write_videos:
                suffix = "success" if done else "failure"
                task_segment = task_description.replace(" ", "_")
                imageio.mimwrite(
                    pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_{suffix}.mp4",
                    [np.asarray(x) for x in replay_images],
                    fps=10,
                )

            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    total_success_rate = float(total_successes) / float(total_episodes)
    logging.info(f"Total success rate: {total_success_rate}")
    logging.info(f"Total episodes: {total_episodes}")

    return {
        "psnr_db": float("nan") if psnr_db is None else float(psnr_db),
        "state_snr_db": float("nan") if state_snr_db is None else float(state_snr_db),
        "jscc_snr_db": float(jscc_snr_db),
        "obs_comm_delay_steps": int(obs_comm_delay_steps),
        "obs_comm_jitter_steps": int(args.obs_comm_jitter_steps),
        "obs_comm_drop_prob": float(obs_comm_drop_prob),
        "act_comm_delay_steps": int(act_comm_delay_steps),
        "act_comm_jitter_steps": int(args.act_comm_jitter_steps),
        "act_comm_drop_prob": float(act_comm_drop_prob),
        "success_rate": total_success_rate,
        "successes": total_successes,
        "episodes": total_episodes,
    }


def _add_awgn_to_target_psnr(img_uint8: np.ndarray, target_psnr_db: float, rng: np.random.Generator) -> np.ndarray:
    if not np.isfinite(target_psnr_db):
        return img_uint8

    img_f32 = img_uint8.astype(np.float32)

    # Strict PSNR definition: PSNR = 10 * log10(MAX_I^2 / MSE), where MAX_I = 255 for uint8 images.
    mse = (255.0**2) / (10.0 ** (target_psnr_db / 10.0))
    noise_std = math.sqrt(mse)
    noisy = img_f32 + rng.normal(loc=0.0, scale=noise_std, size=img_f32.shape).astype(np.float32)
    noisy = np.clip(noisy, 0.0, 255.0)
    return noisy.astype(np.uint8)


def _add_awgn_to_target_snr(signal: np.ndarray, target_snr_db: float, rng: np.random.Generator) -> np.ndarray:
    if not np.isfinite(target_snr_db):
        return signal

    signal_f32 = signal.astype(np.float32)
    signal_power = float(np.mean(np.square(signal_f32)))
    if signal_power <= 0.0:
        return signal_f32

    noise_power = signal_power / (10.0 ** (target_snr_db / 10.0))
    noise_std = math.sqrt(noise_power)
    return signal_f32 + rng.normal(loc=0.0, scale=noise_std, size=signal_f32.shape).astype(np.float32)


def _write_psnr_report(args: Args, psnr_results: List[Dict[str, float]]) -> None:
    report_dir = pathlib.Path(args.psnr_report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    results_sorted = sorted(psnr_results, key=lambda x: float(x["psnr_db"]))
    csv_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_psnr_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["psnr_db", "success_rate", "successes", "episodes"])
        writer.writeheader()
        writer.writerows(results_sorted)

    md_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_psnr_sweep.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("| PSNR (dB) | Success Rate (%) | Successes | Episodes |\n")
        f.write("|---|---:|---:|---:|\n")
        for row in results_sorted:
            f.write(
                f"| {float(row['psnr_db']):.2f} | {float(row['success_rate']) * 100.0:.2f} | {int(row['successes'])} | {int(row['episodes'])} |\n"
            )

    x = [float(r["psnr_db"]) for r in results_sorted]
    y = [float(r["success_rate"]) * 100.0 for r in results_sorted]
    plt.figure(figsize=(7, 4.5))
    plt.plot(x, y, marker="o", linewidth=2)
    plt.xlabel("PSNR (dB)")
    plt.ylabel("Task Success Rate (%)")
    plt.title(f"PSNR vs Success Rate ({args.task_suite_name})")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.gca().invert_xaxis()
    plt.tight_layout()
    fig_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_psnr_sweep.png"
    plt.savefig(fig_path, dpi=160)
    plt.close()

    logging.info(f"Wrote PSNR sweep CSV: {csv_path}")
    logging.info(f"Wrote PSNR sweep markdown table: {md_path}")
    logging.info(f"Wrote PSNR sweep plot: {fig_path}")


def _write_noise_report(args: Args, sweep_results: List[Dict[str, float]]) -> None:
    report_dir = pathlib.Path(args.psnr_report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    def _sort_key(row: Dict[str, float]) -> Tuple[float, float, float]:
        psnr = float(row["psnr_db"])
        state_snr = float(row["state_snr_db"])
        jscc_snr = float(row["jscc_snr_db"])
        psnr_key = -float("inf") if np.isnan(psnr) else psnr
        state_key = -float("inf") if np.isnan(state_snr) else state_snr
        return (psnr_key, state_key, jscc_snr)

    results_sorted = sorted(sweep_results, key=_sort_key)

    csv_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_noise_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["psnr_db", "state_snr_db", "jscc_snr_db", "success_rate", "successes", "episodes"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(results_sorted)

    md_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_noise_sweep.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("| Image PSNR (dB) | State SNR (dB) | JSCC SNR (dB) | Success Rate (%) | Successes | Episodes |\n")
        f.write("|---:|---:|---:|---:|---:|---:|\n")
        for row in results_sorted:
            psnr = float(row["psnr_db"])
            state_snr = float(row["state_snr_db"])
            jscc_snr = float(row["jscc_snr_db"])
            psnr_text = "none" if np.isnan(psnr) else f"{psnr:.2f}"
            state_text = "none" if np.isnan(state_snr) else f"{state_snr:.2f}"
            f.write(
                f"| {psnr_text} | {state_text} | {jscc_snr:.2f} | {float(row['success_rate']) * 100.0:.2f} | "
                f"{int(row['successes'])} | {int(row['episodes'])} |\n"
            )

    psnr_values = sorted({float(r["psnr_db"]) for r in results_sorted if not np.isnan(float(r["psnr_db"]))})
    state_values = sorted({float(r["state_snr_db"]) for r in results_sorted if not np.isnan(float(r["state_snr_db"]))})
    jscc_values = sorted({float(r["jscc_snr_db"]) for r in results_sorted})
    fig_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_noise_sweep.png"

    if len(psnr_values) > 1 and len(state_values) > 1:
        heatmap = np.full((len(state_values), len(psnr_values)), np.nan, dtype=np.float32)
        psnr_to_idx = {v: i for i, v in enumerate(psnr_values)}
        state_to_idx = {v: i for i, v in enumerate(state_values)}
        grouped_2d: Dict[Tuple[float, float], List[float]] = collections.defaultdict(list)
        for row in results_sorted:
            psnr = float(row["psnr_db"])
            state_snr = float(row["state_snr_db"])
            if np.isnan(psnr) or np.isnan(state_snr):
                continue
            grouped_2d[(state_snr, psnr)].append(float(row["success_rate"]) * 100.0)

        for (state_snr, psnr), values in grouped_2d.items():
            heatmap[state_to_idx[state_snr], psnr_to_idx[psnr]] = float(np.mean(values))

        plt.figure(figsize=(8, 5.5))
        im = plt.imshow(heatmap, aspect="auto", origin="lower", cmap="viridis")
        plt.colorbar(im, label="Task Success Rate (%)")
        plt.xticks(np.arange(len(psnr_values)), [f"{x:.0f}" for x in psnr_values])
        plt.yticks(np.arange(len(state_values)), [f"{x:.0f}" for x in state_values])
        plt.xlabel("Image PSNR (dB)")
        plt.ylabel("State SNR (dB)")
        plt.title(f"Noise Sweep Success Rate ({args.task_suite_name})")
        plt.gca().invert_xaxis()
        plt.tight_layout()
        plt.savefig(fig_path, dpi=160)
        plt.close()
    elif len(psnr_values) > 1:
        rows = [r for r in results_sorted if np.isnan(float(r["state_snr_db"]))]
        grouped_psnr: Dict[float, List[float]] = collections.defaultdict(list)
        for row in rows:
            grouped_psnr[float(row["psnr_db"])].append(float(row["success_rate"]) * 100.0)
        x = sorted(grouped_psnr.keys())
        y = [float(np.mean(grouped_psnr[k])) for k in x]
        plt.figure(figsize=(7, 4.5))
        plt.plot(x, y, marker="o", linewidth=2)
        plt.xlabel("Image PSNR (dB)")
        plt.ylabel("Task Success Rate (%)")
        plt.title(f"Image PSNR Sweep ({args.task_suite_name})")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.gca().invert_xaxis()
        plt.tight_layout()
        plt.savefig(fig_path, dpi=160)
        plt.close()
    elif len(state_values) > 1:
        rows = [r for r in results_sorted if np.isnan(float(r["psnr_db"]))]
        grouped_state: Dict[float, List[float]] = collections.defaultdict(list)
        for row in rows:
            grouped_state[float(row["state_snr_db"])].append(float(row["success_rate"]) * 100.0)
        x = sorted(grouped_state.keys())
        y = [float(np.mean(grouped_state[k])) for k in x]
        plt.figure(figsize=(7, 4.5))
        plt.plot(x, y, marker="o", linewidth=2)
        plt.xlabel("State SNR (dB)")
        plt.ylabel("Task Success Rate (%)")
        plt.title(f"State SNR Sweep ({args.task_suite_name})")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=160)
        plt.close()
    elif len(jscc_values) > 1 and len(psnr_values) == 0 and len(state_values) == 0:
        grouped_jscc: Dict[float, List[float]] = collections.defaultdict(list)
        for row in results_sorted:
            grouped_jscc[float(row["jscc_snr_db"])].append(float(row["success_rate"]) * 100.0)
        x = sorted(grouped_jscc.keys())
        y = [float(np.mean(grouped_jscc[k])) for k in x]
        plt.figure(figsize=(7, 4.5))
        plt.plot(x, y, marker="o", linewidth=2)
        plt.xlabel("Swin-JSCC Channel SNR (dB)")
        plt.ylabel("Task Success Rate (%)")
        plt.title(f"Swin-JSCC SNR Sweep ({args.task_suite_name})")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=160)
        plt.close()

    # Backward-compatible outputs for image-only PSNR sweeps.
    has_image_sweep = len(psnr_values) > 1 and len(state_values) == 0
    if has_image_sweep:
        psnr_results = [
            {
                "psnr_db": float(row["psnr_db"]),
                "success_rate": float(row["success_rate"]),
                "successes": int(row["successes"]),
                "episodes": int(row["episodes"]),
            }
            for row in results_sorted
            if np.isnan(float(row["state_snr_db"]))
        ]
        _write_psnr_report(args, psnr_results)

    logging.info(f"Wrote noise sweep CSV: {csv_path}")
    logging.info(f"Wrote noise sweep markdown table: {md_path}")
    if fig_path.exists():
        logging.info(f"Wrote noise sweep plot: {fig_path}")


def _write_comm_report(args: Args, sweep_results: List[Dict[str, float]]) -> None:
    report_dir = pathlib.Path(args.psnr_report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    comm_keys = [
        "obs_comm_delay_steps",
        "obs_comm_jitter_steps",
        "obs_comm_drop_prob",
        "act_comm_delay_steps",
        "act_comm_jitter_steps",
        "act_comm_drop_prob",
    ]

    def _sort_key(row: Dict[str, float]) -> Tuple[float, ...]:
        sort_values = [float(row[k]) for k in comm_keys]
        psnr = float(row["psnr_db"])
        state_snr = float(row["state_snr_db"])
        sort_values.append(-float("inf") if np.isnan(psnr) else psnr)
        sort_values.append(-float("inf") if np.isnan(state_snr) else state_snr)
        return tuple(sort_values)

    results_sorted = sorted(sweep_results, key=_sort_key)
    fieldnames = [
        "obs_comm_delay_steps",
        "obs_comm_jitter_steps",
        "obs_comm_drop_prob",
        "act_comm_delay_steps",
        "act_comm_jitter_steps",
        "act_comm_drop_prob",
        "psnr_db",
        "state_snr_db",
        "jscc_snr_db",
        "success_rate",
        "successes",
        "episodes",
    ]

    csv_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_comm_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results_sorted)

    md_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_comm_sweep.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write(
            "| Obs Delay | Obs Jitter | Obs Drop | Act Delay | Act Jitter | Act Drop | "
            "Image PSNR | State SNR | JSCC SNR | Success Rate (%) | Successes | Episodes |\n"
        )
        f.write("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in results_sorted:
            psnr = float(row["psnr_db"])
            state_snr = float(row["state_snr_db"])
            jscc_snr = float(row["jscc_snr_db"])
            psnr_text = "none" if np.isnan(psnr) else f"{psnr:.2f}"
            state_text = "none" if np.isnan(state_snr) else f"{state_snr:.2f}"
            f.write(
                f"| {int(row['obs_comm_delay_steps'])} | {int(row['obs_comm_jitter_steps'])} | "
                f"{float(row['obs_comm_drop_prob']):.3f} | {int(row['act_comm_delay_steps'])} | "
                f"{int(row['act_comm_jitter_steps'])} | {float(row['act_comm_drop_prob']):.3f} | "
                f"{psnr_text} | {state_text} | {jscc_snr:.2f} | {float(row['success_rate']) * 100.0:.2f} | "
                f"{int(row['successes'])} | {int(row['episodes'])} |\n"
            )

    dims = [
        ("obs_comm_delay_steps", "Observation Delay (steps)"),
        ("obs_comm_drop_prob", "Observation Drop Probability"),
        ("act_comm_delay_steps", "Action Delay (steps)"),
        ("act_comm_drop_prob", "Action Drop Probability"),
    ]
    varying_dims = [
        (key, label, sorted({float(r[key]) for r in results_sorted}))
        for key, label in dims
        if len({float(r[key]) for r in results_sorted}) > 1
    ]

    fig_path = report_dir / f"{args.run_timestamp}_{args.task_suite_name}_comm_sweep.png"
    wrote_plot = False

    if len(varying_dims) == 1:
        key, label, _x_values = varying_dims[0]
        grouped_1d: Dict[float, List[float]] = collections.defaultdict(list)
        for row in results_sorted:
            grouped_1d[float(row[key])].append(float(row["success_rate"]) * 100.0)
        x = sorted(grouped_1d.keys())
        y = [float(np.mean(grouped_1d[k])) for k in x]
        plt.figure(figsize=(7, 4.5))
        plt.plot(x, y, marker="o", linewidth=2)
        plt.xlabel(label)
        plt.ylabel("Task Success Rate (%)")
        plt.title(f"Communication Sweep ({args.task_suite_name})")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=160)
        plt.close()
        wrote_plot = True
    elif len(varying_dims) == 2:
        x_key, x_label, x_values = varying_dims[0]
        y_key, y_label, y_values = varying_dims[1]
        heatmap = np.full((len(y_values), len(x_values)), np.nan, dtype=np.float32)
        x_idx = {v: i for i, v in enumerate(x_values)}
        y_idx = {v: i for i, v in enumerate(y_values)}
        grouped_2d: Dict[Tuple[float, float], List[float]] = collections.defaultdict(list)
        for row in results_sorted:
            xv = float(row[x_key])
            yv = float(row[y_key])
            grouped_2d[(xv, yv)].append(float(row["success_rate"]) * 100.0)

        for (xv, yv), values in grouped_2d.items():
            heatmap[y_idx[yv], x_idx[xv]] = float(np.mean(values))

        plt.figure(figsize=(8, 5.5))
        im = plt.imshow(heatmap, aspect="auto", origin="lower", cmap="viridis")
        plt.colorbar(im, label="Task Success Rate (%)")
        plt.xticks(np.arange(len(x_values)), [f"{x:.2f}" if "drop" in x_key else f"{x:.0f}" for x in x_values])
        plt.yticks(np.arange(len(y_values)), [f"{y:.2f}" if "drop" in y_key else f"{y:.0f}" for y in y_values])
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(f"Communication Sweep ({args.task_suite_name})")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=160)
        plt.close()
        wrote_plot = True

    logging.info(f"Wrote communication sweep CSV: {csv_path}")
    logging.info(f"Wrote communication sweep markdown table: {md_path}")
    if wrote_plot:
        logging.info(f"Wrote communication sweep plot: {fig_path}")
    else:
        logging.info(
            "Skipped communication sweep plot because this run varied 0 or >2 communication dimensions; "
            "CSV/markdown still contain full results."
        )


class _SwinJsccCodec:
    def __init__(self, args: Args) -> None:
        self._device = torch.device(
            args.swin_jscc_device if args.swin_jscc_device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        )
        self._model_name = args.swin_jscc_model
        self._rate_c = int(args.swin_jscc_rate_c)
        self._downsample = 4
        # SwinJSCC stages use window_size=8 after hierarchical downsampling,
        # which requires input H/W to be multiples of 64 to avoid partition errors.
        self._required_multiple = 64

        repo_path = pathlib.Path(args.swin_jscc_repo_path).resolve()
        repo_path_str = os.fspath(repo_path)
        if repo_path_str not in sys.path:
            sys.path.insert(0, repo_path_str)

        from net.network import SwinJSCC

        model_uses_fixed_c = self._model_name in ("SwinJSCC_w/o_SAandRA", "SwinJSCC_w/_SA")
        channel_number = self._rate_c if model_uses_fixed_c else None

        encoder_kwargs, decoder_kwargs = self._build_model_kwargs(
            model_name=self._model_name,
            model_size=args.swin_jscc_model_size,
            channel_number=channel_number,
        )

        swin_args = types.SimpleNamespace(
            multiple_snr=str(int(args.swin_jscc_snr_db)),
            C=str(self._rate_c),
            model=self._model_name,
            channel_type=args.swin_jscc_channel_type,
            distortion_metric="MSE",
        )

        config = types.SimpleNamespace(
            encoder_kwargs=encoder_kwargs,
            decoder_kwargs=decoder_kwargs,
            downsample=self._downsample,
            pass_channel=True,
            device=self._device,
            CUDA=self._device.type == "cuda",
            norm=False,
            logger=None,
        )

        self._net = SwinJSCC(swin_args, config).to(self._device)
        checkpoint = torch.load(args.swin_jscc_checkpoint_path, map_location=self._device)
        self._net.load_state_dict(checkpoint, strict=True)
        self._net.eval()

        logging.info(
            "Loaded Swin-JSCC checkpoint from %s on %s", args.swin_jscc_checkpoint_path, self._device.type
        )

    @staticmethod
    def _build_model_kwargs(
        model_name: str,
        model_size: str,
        channel_number: Optional[int],
    ) -> Tuple[Dict[str, object], Dict[str, object]]:
        image_dims = (3, 256, 256)
        encoder_depths = {
            "small": [2, 2, 2, 2],
            "base": [2, 2, 6, 2],
            "large": [2, 2, 18, 2],
        }
        decoder_depths = {
            "small": [2, 2, 2, 2],
            "base": [2, 6, 2, 2],
            "large": [2, 18, 2, 2],
        }
        if model_size not in encoder_depths:
            raise ValueError(f"Unsupported swin_jscc_model_size: {model_size}")

        encoder_kwargs = dict(
            model=model_name,
            img_size=(image_dims[1], image_dims[2]),
            patch_size=2,
            in_chans=3,
            embed_dims=[128, 192, 256, 320],
            depths=encoder_depths[model_size],
            num_heads=[4, 6, 8, 10],
            C=channel_number,
            window_size=8,
            mlp_ratio=4.0,
            qkv_bias=True,
            qk_scale=None,
            norm_layer=torch.nn.LayerNorm,
            patch_norm=True,
        )
        decoder_kwargs = dict(
            model=model_name,
            img_size=(image_dims[1], image_dims[2]),
            embed_dims=[320, 256, 192, 128],
            depths=decoder_depths[model_size],
            num_heads=[10, 8, 6, 4],
            C=channel_number,
            window_size=8,
            mlp_ratio=4.0,
            qkv_bias=True,
            qk_scale=None,
            norm_layer=torch.nn.LayerNorm,
            patch_norm=True,
        )
        return encoder_kwargs, decoder_kwargs

    def transmit(self, image_uint8: np.ndarray, snr_db: float) -> np.ndarray:
        original_h, original_w = image_uint8.shape[:2]
        pad_h = (self._required_multiple - (original_h % self._required_multiple)) % self._required_multiple
        pad_w = (self._required_multiple - (original_w % self._required_multiple)) % self._required_multiple

        if pad_h or pad_w:
            image_uint8 = np.pad(image_uint8, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

        input_image = image_uint8.astype(np.float32) / 255.0
        x = torch.from_numpy(np.transpose(input_image, (2, 0, 1))).unsqueeze(0).to(self._device)

        with torch.no_grad():
            _, _, h, w = x.shape
            self._net.encoder.update_resolution(h, w)
            self._net.decoder.update_resolution(h // (2**self._downsample), w // (2**self._downsample))

            if self._model_name in ("SwinJSCC_w/_RA", "SwinJSCC_w/_SAandRA"):
                feature, mask = self._net.encoder(x, snr_db, self._rate_c, self._model_name)
                avg_pwr = torch.sum(feature**2) / mask.sum()
                noisy_feature = self._net.channel.forward(feature, snr_db, avg_pwr)
                noisy_feature = noisy_feature * mask
            else:
                feature = self._net.encoder(x, snr_db, self._rate_c, self._model_name)
                noisy_feature = self._net.channel.forward(feature, snr_db, False)

            recon = self._net.decoder(noisy_feature, snr_db, self._model_name)

        recon = recon.clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
        recon_uint8 = (recon * 255.0).round().astype(np.uint8)

        if pad_h or pad_w:
            recon_uint8 = recon_uint8[:original_h, :original_w]

        return recon_uint8


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
