"""Read the traffic situation around the ego vehicle from highway-env.

The model itself only receives the camera frame and the instruction. The scene state is used by
the safety shield, the evaluation, and the scripted backend that stands in for a model in tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Neighbour:
    gap: float          # bumper-to-bumper distance along the road [m], inf if none
    rel_speed: float    # other speed - ego speed [m/s]
    vehicle_id: int = -1


@dataclass
class LaneView:
    lane: int
    front: Neighbour
    rear: Neighbour


@dataclass
class SceneState:
    ego_lane: int
    n_lanes: int
    ego_speed: float
    ego_x: float
    crashed: bool
    lanes: dict[int, LaneView] = field(default_factory=dict)

    @property
    def rightmost(self) -> int:
        return self.n_lanes - 1

    def describe(self) -> str:
        parts = [f"Ego in lane {self.ego_lane} of {self.n_lanes} (0 = left-most), speed {self.ego_speed:.1f} m/s."]
        for lane, lv in sorted(self.lanes.items()):
            f = "none" if lv.front.gap == np.inf else f"{lv.front.gap:.0f} m ahead ({lv.front.rel_speed:+.1f} m/s)"
            r = "none" if lv.rear.gap == np.inf else f"{lv.rear.gap:.0f} m behind ({lv.rear.rel_speed:+.1f} m/s)"
            parts.append(f"Lane {lane}: front {f}, rear {r}.")
        return " ".join(parts)


VEHICLE_LENGTH = 5.0


def read_scene(env) -> SceneState:
    u = env.unwrapped
    ego = u.vehicle
    n_lanes = len(u.road.network.all_side_lanes(ego.lane_index))
    ego_lane = ego.lane_index[2]
    lanes: dict[int, LaneView] = {}
    for lane in range(n_lanes):
        front = Neighbour(np.inf, 0.0)
        rear = Neighbour(np.inf, 0.0)
        for v in u.road.vehicles:
            if v is ego or v.lane_index[2] != lane:
                continue
            dx = v.position[0] - ego.position[0]
            gap = abs(dx) - VEHICLE_LENGTH
            if dx >= 0 and gap < front.gap:
                front = Neighbour(gap, v.speed - ego.speed, id(v))
            elif dx < 0 and gap < rear.gap:
                rear = Neighbour(gap, v.speed - ego.speed, id(v))
        lanes[lane] = LaneView(lane, front, rear)
    return SceneState(ego_lane, n_lanes, float(ego.speed), float(ego.position[0]), bool(ego.crashed), lanes)
