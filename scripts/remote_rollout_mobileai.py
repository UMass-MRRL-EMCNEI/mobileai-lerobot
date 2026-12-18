"""Wrapper around ``lerobot-rollout`` adding ``--robot.type=mobileai_arms_only``.

``mobileai_arms_only`` wraps ``BiWidowXAIFollowerRobot`` (arms + cameras, without connecting
to the ``TrossenSlate`` mobile base), enables ``supports_position_hold = True``, and exposes
the two bypassed mobile-base dimensions as ``base_x_vel.pos`` and ``base_theta_vel.pos``.
This lets 16-dim checkpoints run through standard ``lerobot-rollout --inference.type=remote``
with full support for ``--interactive=true``, ``--display_data=true``, ``/start``, ``/stop``,
``/reset``, and ``/subtask``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lerobot.robots import Robot, RobotConfig
from lerobot.scripts.lerobot_rollout import main as rollout_main
from lerobot_robot_trossen import BiWidowXAIFollowerRobot, BiWidowXAIFollowerRobotConfig

BYPASSED_BASE_KEYS = ("base_x_vel.pos", "base_theta_vel.pos")


@RobotConfig.register_subclass("mobileai_arms_only")
@dataclass
class MobileAIArmsOnlyRobotConfig(BiWidowXAIFollowerRobotConfig):
    """Configuration for arm-only Mobile AI operation with 16-dim policies."""

    # Kept for flag compatibility with mobileai_robot; ignored because base is not connected.
    enable_base_motor_torque: bool = False


class MobileAIArmsOnlyRobot(Robot):
    """Arm-only Mobile AI driver compatible with ``lerobot-rollout --inference.type=remote``."""

    config_class = MobileAIArmsOnlyRobotConfig
    name = "mobileai_arms_only"
    supports_position_hold = True

    def __init__(self, config: MobileAIArmsOnlyRobotConfig):
        super().__init__(config)
        self.config = config
        self.arms = BiWidowXAIFollowerRobot(config)
        self.cameras = self.arms.cameras

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self.arms.observation_features, **{k: float for k in BYPASSED_BASE_KEYS}}

    @property
    def action_features(self) -> dict[str, type]:
        return {**self.arms.action_features, **{k: float for k in BYPASSED_BASE_KEYS}}

    @property
    def is_connected(self) -> bool:
        return self.arms.is_connected

    def connect(self, calibrate: bool = True) -> None:
        self.arms.connect(calibrate=calibrate)

    @property
    def is_calibrated(self) -> bool:
        return self.arms.is_calibrated

    def calibrate(self) -> None:
        self.arms.calibrate()

    def configure(self) -> None:
        self.arms.configure()

    def get_observation(self) -> dict[str, Any]:
        obs = self.arms.get_observation()
        for key in BYPASSED_BASE_KEYS:
            obs[key] = 0.0
        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        arm_cmd = {k: action[k] for k in self.arms.action_features}
        applied = self.arms.send_action(arm_cmd)
        for key in BYPASSED_BASE_KEYS:
            applied[key] = 0.0
        return applied

    def disconnect(self) -> None:
        self.arms.disconnect()


if __name__ == "__main__":
    rollout_main()
