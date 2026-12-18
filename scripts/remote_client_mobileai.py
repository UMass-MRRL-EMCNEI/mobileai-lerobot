"""Remote inference client for Mobile AI supporting 16-dim checkpoints with optional base bypass.

Uses ``RemoteClient``, ``RemoteInferenceEngine``, and ``dispatch_tick`` directly instead of
``lerobot-rollout --inference.type=remote`` so that:
1. A 16-dim checkpoint (14 arm joints + ``x.vel``, ``theta.vel``) can run arm-only
   (``--bypass-base``, default) without connecting or commanding the ``TrossenSlate`` mobile base.
2. Safe ``hold()`` behavior is implemented explicitly (holding the last applied arm ``.pos``
   targets and zeroing base velocity when active) so ``action_starvation_grace_s`` works.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import time
from dataclasses import dataclass
from threading import Event
from typing import Any

import draccus
import numpy as np
import torch

from lerobot.cameras import CameraConfig  # noqa: F401
from lerobot.cameras.configs import Cv2Rotation  # noqa: F401
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.inference import RemoteInferenceConfig, dispatch_tick
from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
from lerobot.utils.action_interpolator import ActionInterpolator

logger = logging.getLogger(__name__)

# Maps server camera feature names (both SmolVLA camera1/2/3 and ACT cam_*) to Mobile AI cameras.
CAMERA_FEATURE_TO_ROBOT_KEY: dict[str, str] = {
    "observation.images.camera1": "cam_high",
    "observation.images.camera2": "cam_right_wrist",
    "observation.images.camera3": "cam_left_wrist",
    "observation.images.cam_high": "cam_high",
    "observation.images.cam_right_wrist": "cam_right_wrist",
    "observation.images.cam_left_wrist": "cam_left_wrist",
}


class MockMobileRobot:
    """In-memory robot double for loopback testing without physical arms or cameras."""

    def __init__(self, action_names: list[str], camera_shapes: dict[str, tuple[int, ...]], bypass_base: bool):
        self.bypass_base = bypass_base
        self.camera_shapes = camera_shapes
        self.arm_keys = [name for name in action_names if name.endswith(".pos")]
        self.sent_actions: list[dict[str, float]] = []
        self.hold_count = 0
        self.last_arm_pos = {key: 0.0 for key in self.arm_keys}
        self.connected = False

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def get_observation(self) -> dict[str, Any]:
        obs: dict[str, Any] = dict(self.last_arm_pos)
        if not self.bypass_base:
            obs["x.vel"] = 0.0
            obs["theta.vel"] = 0.0
        for cam_key, shape in self.camera_shapes.items():
            obs[cam_key] = np.zeros(shape, dtype=np.uint8)
        return obs

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        applied = {key: float(action[key]) for key in self.arm_keys}
        if not self.bypass_base:
            applied["x.vel"] = float(action.get("x.vel", 0.0))
            applied["theta.vel"] = float(action.get("theta.vel", 0.0))
        self.last_arm_pos = {key: applied[key] for key in self.arm_keys}
        self.sent_actions.append(applied)
        return applied


class HardwareAdapter:
    """Adapts ``BiWidowXAIFollowerRobot``, ``MobileAIRobot``, or ``MockMobileRobot`` to the client loop."""

    def __init__(
        self,
        robot: Any,
        *,
        action_names: tuple[str, ...],
        image_features: list[Any],
        bypass_base: bool,
    ) -> None:
        self.robot = robot
        self.action_names = action_names
        self.image_features = image_features
        self.bypass_base = bypass_base
        self.arm_keys = [name for name in action_names if name.endswith(".pos")]
        self._last_applied_arms: dict[str, float] | None = None
        self._initial_arms: dict[str, float] | None = None

    def connect(self) -> None:
        self.robot.connect()
        obs = self.robot.get_observation()
        self._initial_arms = {key: float(obs[key]) for key in self.arm_keys}
        self._last_applied_arms = dict(self._initial_arms)

    def disconnect(self, return_to_initial: bool) -> None:
        if return_to_initial and self._initial_arms is not None and self._last_applied_arms is not None:
            self._smooth_return_to_initial(steps=60, hz=30.0)
        self.robot.disconnect()

    def _smooth_return_to_initial(self, steps: int, hz: float) -> None:
        """Linearly interpolate arms back to their startup pose with zero base velocity."""
        assert self._initial_arms is not None and self._last_applied_arms is not None
        start = dict(self._last_applied_arms)
        goal = self._initial_arms
        period = 1.0 / hz
        for idx in range(1, steps + 1):
            t0 = time.perf_counter()
            alpha = idx / steps
            cmd = {k: start[k] + alpha * (goal[k] - start[k]) for k in self.arm_keys}
            if not self.bypass_base:
                cmd["x.vel"] = 0.0
                cmd["theta.vel"] = 0.0
            try:
                self.robot.send_action(cmd)
            except Exception as exc:
                logger.warning("Failed during return-to-initial: %s", exc)
                return
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))

    def capture_server_observation(self) -> dict[str, np.ndarray]:
        """Read hardware observation and pack it in the server's exact feature schema."""
        raw = self.robot.get_observation()
        # Update fallback pose before first dispatched action.
        if self._last_applied_arms is None:
            self._last_applied_arms = {key: float(raw[key]) for key in self.arm_keys}

        state_vals = [
            0.0 if (self.bypass_base and name in {"x.vel", "theta.vel", "base_x_vel.pos", "base_theta_vel.pos"}) else float(raw[name])
            for name in self.action_names
        ]
        obs_payload: dict[str, np.ndarray] = {
            "observation.state": np.asarray(state_vals, dtype=np.float32),
        }
        for feat in self.image_features:
            robot_cam_key = CAMERA_FEATURE_TO_ROBOT_KEY.get(feat.name, feat.name.removeprefix("observation.images."))
            frame = raw[robot_cam_key]
            if frame.shape != feat.shape or frame.dtype != np.uint8:
                raise ValueError(
                    f"Camera '{robot_cam_key}' produced {frame.shape}/{frame.dtype}, expected {feat.shape}/uint8"
                )
            obs_payload[feat.name] = np.ascontiguousarray(frame, dtype=np.uint8)
        return obs_payload

    def send(self, target: torch.Tensor) -> None:
        """Dispatch canonical target tensor to arms (and optionally base)."""
        vec = target.detach().cpu().tolist()
        cmd = {name: float(val) for name, val in zip(self.action_names, vec, strict=True)}
        if self.bypass_base:
            cmd = {k: cmd[k] for k in self.arm_keys}
        applied = self.robot.send_action(cmd)
        self._last_applied_arms = {k: float(applied[k]) for k in self.arm_keys}

    def hold(self) -> None:
        """Refresh the last applied arm targets while keeping base velocity zero."""
        if hasattr(self.robot, "hold_count"):
            self.robot.hold_count += 1
        if self._last_applied_arms is None:
            return
        cmd = dict(self._last_applied_arms)
        if not self.bypass_base:
            cmd["x.vel"] = 0.0
            cmd["theta.vel"] = 0.0
        applied = self.robot.send_action(cmd)
        self._last_applied_arms = {k: float(applied[k]) for k in self.arm_keys}


@dataclass
class RunStats:
    ticks: int = 0
    dispatched: int = 0
    held: int = 0


def _parse_cameras(cameras_json: str) -> dict[str, CameraConfig]:
    """Parse ``$CAMERA_CONFIG`` JSON/draccus dict into LeRobot camera configs."""
    if not cameras_json.strip():
        return {}
    # Allow trailing commas / single quotes commonly present in shell CAMERA_CONFIG snippets.
    try:
        raw = json.loads(cameras_json)
    except json.JSONDecodeError:
        import ast

        raw = ast.literal_eval(cameras_json)
    return {name: draccus.decode(CameraConfig, cfg) for name, cfg in raw.items()}


def _build_robot(args: argparse.Namespace, action_names: list[str], image_features: list[Any]) -> Any:
    camera_shapes = {
        CAMERA_FEATURE_TO_ROBOT_KEY.get(f.name, f.name.removeprefix("observation.images.")): f.shape
        for f in image_features
    }
    if args.mock_robot:
        return MockMobileRobot(action_names, camera_shapes, bypass_base=args.bypass_base)

    cameras = _parse_cameras(args.cameras_json)
    if args.bypass_base:
        from lerobot_robot_trossen import BiWidowXAIFollowerRobot, BiWidowXAIFollowerRobotConfig

        cfg = BiWidowXAIFollowerRobotConfig(
            id="mobile_follower_arms",
            left_arm_ip_address=args.left_arm_ip,
            right_arm_ip_address=args.right_arm_ip,
            left_arm_config_file=args.left_arm_config,
            right_arm_config_file=args.right_arm_config,
            left_arm_max_relative_target=args.max_relative_target,
            right_arm_max_relative_target=args.max_relative_target,
            min_time_to_move_multiplier=args.min_time_to_move_multiplier,
            cameras=cameras,
        )
        return BiWidowXAIFollowerRobot(cfg)

    from lerobot_robot_trossen import MobileAIRobot, MobileAIRobotConfig

    cfg = MobileAIRobotConfig(
        id="mobile_follower",
        left_arm_ip_address=args.left_arm_ip,
        right_arm_ip_address=args.right_arm_ip,
        left_arm_config_file=args.left_arm_config,
        right_arm_config_file=args.right_arm_config,
        left_arm_max_relative_target=args.max_relative_target,
        right_arm_max_relative_target=args.max_relative_target,
        min_time_to_move_multiplier=args.min_time_to_move_multiplier,
        cameras=cameras,
    )
    return MobileAIRobot(cfg)


def run_client(args: argparse.Namespace) -> RunStats:
    """Connect to the policy server, admit the robot schema, and run the control loop."""
    config = RemoteInferenceConfig(
        endpoint=args.endpoint,
        deployment=args.deployment,
        semantics=args.semantics,
        mode=args.mode,
        refill_seconds=args.refill_seconds,
        chunk_merge=args.chunk_merge,
        encoding=args.encoding,
        action_starvation_grace_s=args.starvation_grace_s,
    )

    client = RemoteClient.connect(config)
    capabilities = client.capabilities
    client.admit(
        features=capabilities.features,
        action_feature=capabilities.action_feature,
        semantics=config.semantics,
        action_interval=capabilities.action_interval,
        mode=config.mode,
    )
    action_names = capabilities.action_feature.names
    if not action_names:
        client.close()
        raise ValueError("Server action_feature must declare explicit component names")

    image_features = [f for f in capabilities.features if f.kind == "rgb"]
    robot = _build_robot(args, list(action_names), image_features)
    adapter = HardwareAdapter(
        robot,
        action_names=action_names,
        image_features=image_features,
        bypass_base=args.bypass_base,
    )
    adapter.connect()

    engine = RemoteInferenceEngine(client, config, task=args.task)
    interpolator = ActionInterpolator(multiplier=args.interpolation_multiplier)
    shutdown = Event()

    def _on_sigint(_sig: int, _frame: Any) -> None:
        shutdown.set()

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)
    stats = RunStats()
    period = 1.0 / (args.fps * args.interpolation_multiplier)
    started = time.monotonic()

    engine.start()
    engine.resume()
    try:
        while not shutdown.is_set():
            tick_start = time.monotonic()
            if args.duration is not None and (tick_start - started) >= args.duration:
                break
            if args.max_steps is not None and stats.dispatched >= args.max_steps:
                break

            obs_payload = adapter.capture_server_observation()
            engine.submit_observation(obs_payload, capture_time=tick_start)
            dispatched = dispatch_tick(engine, interpolator, send=adapter.send, hold=adapter.hold)
            stats.ticks += 1
            if dispatched is None:
                stats.held += 1
            else:
                stats.dispatched += 1

            if engine.failed:
                raise RuntimeError(f"Remote inference faulted: {engine.failure_reason}")

            elapsed = time.monotonic() - tick_start
            sleep_s = period - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        engine.stop()
        adapter.disconnect(return_to_initial=args.return_to_initial and not args.mock_robot)

    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mobile AI remote inference client (16-dim compatible)")
    parser.add_argument("--endpoint", default="tcp/127.0.0.1:7447")
    parser.add_argument("--deployment", default="mobileai_smolvla")
    parser.add_argument("--semantics", default="mobileai-wxai-16d-v1")
    parser.add_argument("--mode", choices=["chunk", "rtc_guided"], default="rtc_guided")
    parser.add_argument("--chunk-merge", choices=["auto", "append", "aligned"], default="auto")
    parser.add_argument("--refill-seconds", type=float, default=0.9)
    parser.add_argument("--starvation-grace-s", type=float, default=1.0)
    parser.add_argument("--encoding", choices=["raw", "jpeg"], default="raw")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--interpolation-multiplier", type=int, default=1)
    parser.add_argument("--task", default="Pick up the pouch")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--bypass-base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--return-to-initial", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mock-robot", action="store_true", help="Run against an in-memory mock robot")
    parser.add_argument("--left-arm-ip", default=os.getenv("LF_IP", "192.168.1.5"))
    parser.add_argument("--right-arm-ip", default=os.getenv("RF_IP", "192.168.1.4"))
    parser.add_argument("--left-arm-config", default=os.getenv("LF_CONFIG", "config_left_follower_clara.yaml"))
    parser.add_argument("--right-arm-config", default=os.getenv("RF_CONFIG", "config_right_follower_clara.yaml"))
    parser.add_argument("--max-relative-target", type=float, default=5.0)
    parser.add_argument("--min-time-to-move-multiplier", type=float, default=6.0)
    parser.add_argument("--cameras-json", default=os.getenv("CAMERA_CONFIG", ""))
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    args = build_arg_parser().parse_args()
    stats = run_client(args)
    logger.info("Remote client finished: ticks=%d dispatched=%d held=%d", stats.ticks, stats.dispatched, stats.held)


if __name__ == "__main__":
    main()
