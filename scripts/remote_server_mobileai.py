"""Policy-agnostic wrapper around ``lerobot-policy-server`` for Mobile AI checkpoints.

Instead of maintaining a separate YAML per policy/checkpoint, pass ``--model.repo_or_path=<path>``
directly on the CLI. When ``--config_path`` is omitted, this launcher inspects the checkpoint's
``config.json`` and normalizer safetensors to synthesize a temporary ``ServerConfig`` YAML in
``/tmp`` (and patches stale ``observation.state.shape`` metadata in a temporary ``/tmp`` symlinked
checkpoint copy when needed), cleaning up all temporary files on exit so your saved checkpoint
remains untouched for local inference.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml
from safetensors import safe_open

from lerobot.remote_inference.deployment import resolve_artifact
from lerobot.scripts.lerobot_policy_server import main as server_main

RTC_CAPABLE_POLICIES = {"smolvla", "pi0", "pi05", "evo1", "groot", "fineart_vla", "molmoact2"}

ARM_14_NAMES = [
    "left_joint_0.pos",
    "left_joint_1.pos",
    "left_joint_2.pos",
    "left_joint_3.pos",
    "left_joint_4.pos",
    "left_joint_5.pos",
    "left_left_carriage_joint.pos",
    "right_joint_0.pos",
    "right_joint_1.pos",
    "right_joint_2.pos",
    "right_joint_3.pos",
    "right_joint_4.pos",
    "right_joint_5.pos",
    "right_left_carriage_joint.pos",
]
MOBILEAI_16_NAMES = [*ARM_14_NAMES, "base_x_vel.pos", "base_theta_vel.pos"]


def _extract_cli_value(argv: list[str], flag: str) -> str | None:
    prefix = f"{flag}="
    for idx, arg in enumerate(argv):
        if arg.startswith(prefix):
            return arg[len(prefix) :]
        if arg == flag and idx + 1 < len(argv):
            return argv[idx + 1]
    return None


def _pop_cli_int(argv: list[str], flag: str) -> tuple[int | None, list[str]]:
    prefix = f"{flag}="
    out: list[str] = []
    val: int | None = None
    skip_next = False
    for idx, arg in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if arg.startswith(prefix):
            val = int(arg[len(prefix) :])
        elif arg == flag and idx + 1 < len(argv):
            val = int(argv[idx + 1])
            skip_next = True
        else:
            out.append(arg)
    return val, out


def _detect_normalizer_state_dim(ckpt_dir: Path) -> int | None:
    for safetensors_path in sorted(ckpt_dir.glob("*normalizer_processor.safetensors")):
        with safe_open(str(safetensors_path), framework="pt") as handle:
            if "observation.state.mean" in handle.keys():
                shape = handle.get_tensor("observation.state.mean").shape
                if len(shape) == 1:
                    return int(shape[0])
    return None


def _names_for_dim(dim: int) -> list[str]:
    if dim == 16:
        return MOBILEAI_16_NAMES
    if dim == 14:
        return ARM_14_NAMES
    raise ValueError(f"Unsupported Mobile AI state/action dim {dim}; expected 14 or 16.")


def _default_camera_hw() -> tuple[int, int] | None:
    cam_env = os.getenv("CAMERA_CONFIG", "").strip()
    if not cam_env:
        return None
    try:
        raw = json.loads(cam_env)
    except json.JSONDecodeError:
        import ast

        raw = ast.literal_eval(cam_env)
    first = next(iter(raw.values()), None)
    if isinstance(first, dict) and "height" in first and "width" in first:
        return int(first["height"]), int(first["width"])
    return None


def _prepare_patched_checkpoint(ckpt_dir: Path) -> tuple[Path, Path | None, dict[str, Any]]:
    config_path = ckpt_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Checkpoint config.json not found in {ckpt_dir}")
    cfg = json.loads(config_path.read_text())
    obs_state = (cfg.get("input_features") or {}).get("observation.state")
    normalizer_dim = _detect_normalizer_state_dim(ckpt_dir)
    if isinstance(obs_state, dict) and normalizer_dim is not None and obs_state.get("shape") != [normalizer_dim]:
        tmpdir = Path(tempfile.mkdtemp(prefix="lerobot_remote_ckpt_"))
        for item in ckpt_dir.iterdir():
            if item.name == "config.json":
                obs_state["shape"] = [normalizer_dim]
                (tmpdir / "config.json").write_text(json.dumps(cfg, indent=2))
            else:
                os.symlink(item.resolve(), tmpdir / item.name)
        return tmpdir, tmpdir, cfg
    return ckpt_dir, None, cfg


def _build_auto_server_yaml(
    cfg: dict[str, Any],
    *,
    effective_ckpt_path: Path,
    camera_height: int | None,
    camera_width: int | None,
) -> dict[str, Any]:
    policy_type = cfg["type"]
    supports_rtc = policy_type in RTC_CAPABLE_POLICIES

    training_max_delay = int(cfg.get("rtc_training_max_delay") or 0)
    if supports_rtc:
        rtc_mode = "trained" if (policy_type == "pi05" and training_max_delay > 0) else "guided"
        supported_modes = ["chunk", f"rtc_{rtc_mode}"]
        chunk_size = int(cfg.get("chunk_size") or 50)
        rtc_horizon = (
            min(10, training_max_delay, max(1, chunk_size - training_max_delay))
            if rtc_mode == "trained"
            else 10
        )
        rtc_block: dict[str, Any] = {
            "enabled": True,
            "mode": rtc_mode,
            "execution_horizon": rtc_horizon,
            "max_guidance_weight": 10.0,
            "prefix_attention_schedule": "EXP",
        }
    else:
        supported_modes = ["chunk"]
        rtc_block = {"enabled": False}

    input_features = cfg.get("input_features") or {}
    output_features = cfg.get("output_features") or {}
    state_dim = int(input_features["observation.state"]["shape"][0])
    action_dim = int(output_features["action"]["shape"][0])
    semantics = f"mobileai-wxai-{action_dim}d-v1"

    env_hw = _default_camera_hw()
    resizes_inputs = cfg.get("resize_imgs_with_padding") is not None

    features: list[dict[str, Any]] = [
        {
            "name": "observation.state",
            "shape": [state_dim],
            "dtype": "float32",
            "names": _names_for_dim(state_dim),
            "semantics": semantics,
        }
    ]
    for feat_name, feat_meta in input_features.items():
        if feat_meta.get("type") != "VISUAL":
            continue
        _, ckpt_h, ckpt_w = feat_meta["shape"]
        if camera_height is not None and camera_width is not None:
            h, w = camera_height, camera_width
        elif resizes_inputs and env_hw is not None:
            h, w = env_hw
        elif resizes_inputs:
            h, w = 480, 640
        else:
            h, w = int(ckpt_h), int(ckpt_w)
        features.append(
            {
                "name": feat_name,
                "shape": [h, w, 3],
                "dtype": "uint8",
                "kind": "rgb",
                "semantics": f"rgb-{feat_name.removeprefix('observation.images.')}-v1",
            }
        )

    return {
        "deployment": "mobileai",
        "model": {
            "repo_or_path": str(effective_ckpt_path),
            "revision": None,
            "device": "cuda",
        },
        "execution": {
            "supported_modes": supported_modes,
            "action_fps": 30.0,
            "rtc": rtc_block,
            "action_deadline_s": 5.0,
            "idle_timeout_s": 10.0,
            "warmup_calls": 2,
        },
        "language": {"enabled": False, "deadline_s": 60.0},
        "zenoh": {"mode": "peer", "listen_endpoints": ["tcp/127.0.0.1:7447"]},
        "semantics": semantics,
        "robot_type": "mobileai_arms_only" if action_dim == 16 else "bi_widowxai_follower_robot",
        "features": features,
        "action_feature": {
            "name": "action",
            "shape": [action_dim],
            "dtype": "float32",
            "names": _names_for_dim(action_dim),
            "semantics": semantics,
        },
    }


def main() -> None:
    argv = list(sys.argv[1:])
    camera_height, argv = _pop_cli_int(argv, "--camera-height")
    camera_width, argv = _pop_cli_int(argv, "--camera-width")

    config_path = _extract_cli_value(argv, "--config_path")
    repo_or_path = _extract_cli_value(argv, "--model.repo_or_path")
    revision = _extract_cli_value(argv, "--model.revision")

    if not config_path and not repo_or_path:
        raise SystemExit("Provide --model.repo_or_path=<checkpoint_or_repo> (or --config_path=<yaml>).")

    cleanup_dirs: list[Path] = []
    try:
        if config_path:
            cfg_file = Path(config_path)
            if not repo_or_path and cfg_file.is_file():
                data = yaml.safe_load(cfg_file.read_text()) or {}
                repo_or_path = (data.get("model") or {}).get("repo_or_path")
                revision = revision or (data.get("model") or {}).get("revision")
            if repo_or_path and Path(repo_or_path).is_dir():
                effective_ckpt, patched_dir, _ = _prepare_patched_checkpoint(Path(repo_or_path))
                if patched_dir is not None:
                    cleanup_dirs.append(patched_dir)
                    argv = [*argv, f"--model.repo_or_path={effective_ckpt}"]
        else:
            assert repo_or_path is not None
            resolved_dir = resolve_artifact(repo_or_path, revision)
            effective_ckpt, patched_dir, ckpt_cfg = _prepare_patched_checkpoint(resolved_dir)
            if patched_dir is not None:
                cleanup_dirs.append(patched_dir)
            yaml_dir = Path(tempfile.mkdtemp(prefix="lerobot_remote_cfg_"))
            cleanup_dirs.append(yaml_dir)
            auto_yaml = yaml_dir / "server.yaml"
            auto_cfg = _build_auto_server_yaml(
                ckpt_cfg,
                effective_ckpt_path=effective_ckpt,
                camera_height=camera_height,
                camera_width=camera_width,
            )
            auto_yaml.write_text(yaml.safe_dump(auto_cfg, sort_keys=False))
            argv = [f"--config_path={auto_yaml}", *argv]
            if patched_dir is not None:
                argv = [*argv, f"--model.repo_or_path={effective_ckpt}"]

        sys.argv = [sys.argv[0], *argv]
        server_main()
    finally:
        for tmp in cleanup_dirs:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
