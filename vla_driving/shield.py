"""Rule-based safety shield between the vision-language model and the vehicle.

The model proposes a high-level action; the shield only lets it through if it is safe for the
current traffic, otherwise it substitutes the safest alternative and records why.
"""
from __future__ import annotations

from dataclasses import dataclass

from .actions import DrivingAction
from .scene import LaneView, SceneState


@dataclass
class ShieldConfig:
    min_front_gap: float = 15.0     # m, required in the target lane ahead ...
    min_rear_gap: float = 10.0      # m, ... and behind
    time_headway: float = 1.0       # s, gaps must also be at least speed x headway
    min_ttc: float = 4.0            # s, time to collision with a closing vehicle (decisions are 1 Hz)
    max_speed: float = 30.0         # m/s
    min_speed: float = 10.0         # m/s


@dataclass
class ShieldDecision:
    action: DrivingAction
    intervened: bool
    reason: str = ""


def _ttc(gap: float, closing_speed: float) -> float:
    return gap / closing_speed if closing_speed > 1e-3 else float("inf")


class SafetyShield:
    def __init__(self, cfg: ShieldConfig | None = None):
        self.cfg = cfg or ShieldConfig()

    def _front_needed(self, speed: float) -> float:
        return max(self.cfg.min_front_gap, self.cfg.time_headway * speed)

    def lane_is_safe(self, lv: LaneView, ego_speed: float) -> tuple[bool, str]:
        c = self.cfg
        if lv.front.gap < self._front_needed(ego_speed):
            return False, f"front gap {lv.front.gap:.0f} m in lane {lv.lane}"
        if lv.rear.gap < max(c.min_rear_gap, c.time_headway * (ego_speed + lv.rear.rel_speed)):
            return False, f"rear gap {lv.rear.gap:.0f} m in lane {lv.lane}"
        if _ttc(lv.front.gap, -lv.front.rel_speed) < c.min_ttc:
            return False, f"closing on vehicle ahead in lane {lv.lane}"
        if _ttc(lv.rear.gap, lv.rear.rel_speed) < c.min_ttc:
            return False, f"vehicle approaching fast from behind in lane {lv.lane}"
        return True, ""

    def _own_lane_needs_braking(self, scene: SceneState) -> bool:
        own = scene.lanes[scene.ego_lane]
        closing = _ttc(own.front.gap, -own.front.rel_speed)
        too_close = own.front.gap < self._front_needed(scene.ego_speed)
        return (closing < self.cfg.min_ttc or too_close) and scene.ego_speed > self.cfg.min_speed

    def _fallback(self, scene: SceneState) -> str:
        return "SLOWER" if self._own_lane_needs_braking(scene) else "IDLE"

    def filter(self, proposed: DrivingAction, scene: SceneState) -> ShieldDecision:
        c = self.cfg
        a = proposed.meta_action
        own = scene.lanes[scene.ego_lane]

        if a in ("LANE_LEFT", "LANE_RIGHT"):
            target = scene.ego_lane + (-1 if a == "LANE_LEFT" else 1)
            if not 0 <= target < scene.n_lanes:
                return self._replace(proposed, self._fallback(scene), "no lane on that side")
            ok, why = self.lane_is_safe(scene.lanes[target], scene.ego_speed)
            if not ok:
                return self._replace(proposed, self._fallback(scene), f"unsafe lane change: {why}")
            return ShieldDecision(proposed, False)

        if a == "FASTER":
            if scene.ego_speed >= c.max_speed:
                return self._replace(proposed, self._fallback(scene), "already at the speed limit")
            closing = _ttc(own.front.gap, -own.front.rel_speed)
            if own.front.gap < 2 * self._front_needed(scene.ego_speed) or closing < 2 * c.min_ttc:
                return self._replace(proposed, self._fallback(scene), "vehicle ahead too close to speed up")
            return ShieldDecision(proposed, False)

        if a == "SLOWER" and scene.ego_speed <= c.min_speed:
            return self._replace(proposed, "IDLE", "already at minimum speed")

        if a == "IDLE" and self._own_lane_needs_braking(scene):
            return self._replace(proposed, "SLOWER", "too close to the vehicle ahead")
        return ShieldDecision(proposed, False)

    @staticmethod
    def _replace(proposed: DrivingAction, new: str, reason: str) -> ShieldDecision:
        return ShieldDecision(DrivingAction(new, f"shield: {reason}", True, proposed.raw), True, reason)
