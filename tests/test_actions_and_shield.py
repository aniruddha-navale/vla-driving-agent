import math

import pytest

from vla_driving.actions import parse_action
from vla_driving.instructions import parse_intent
from vla_driving.scene import LaneView, Neighbour, SceneState
from vla_driving.shield import SafetyShield

INF = math.inf


def scene(ego_lane=1, speed=25.0, lanes=None, n=3):
    default = {i: LaneView(i, Neighbour(INF, 0.0), Neighbour(INF, 0.0)) for i in range(n)}
    default.update(lanes or {})
    return SceneState(ego_lane, n, speed, 0.0, False, default)


# ---------------- parser ----------------
@pytest.mark.parametrize("reply,expected", [
    ('{"meta_action": "LANE_LEFT", "reasoning": "slow car ahead"}', "LANE_LEFT"),
    ('```json\n{"meta_action": "faster", "reasoning": "clear road"}\n```', "FASTER"),
    ('Sure! Here is my answer: {"meta_action": "brake", "reasoning": "x"} Hope it helps.', "SLOWER"),
    ('{"meta_action": "keep lane"}', "IDLE"),
])
def test_parser_accepts_common_reply_formats(reply, expected):
    a = parse_action(reply)
    assert a.meta_action == expected
    assert a.valid


def test_parser_falls_back_to_idle_on_garbage():
    a = parse_action("I am not sure what to do.")
    assert a.meta_action == "IDLE"
    assert not a.valid


def test_parser_free_text_action_is_flagged_invalid():
    a = parse_action("I would change lanes: LANE_RIGHT")
    assert a.meta_action == "LANE_RIGHT"
    assert not a.valid


# ---------------- intents ----------------
@pytest.mark.parametrize("text,kind", [
    ("Drive at about 20 m/s.", "speed"),
    ("Overtake the car in front of us.", "overtake"),
    ("Get into the left-most lane.", "lane"),
    ("Please keep to the right lane.", "lane"),
    ("Just drive.", "cruise"),
])
def test_intent_grammar(text, kind):
    assert parse_intent(text).kind == kind


# ---------------- shield ----------------
def test_shield_blocks_lane_change_into_occupied_gap():
    s = scene(lanes={0: LaneView(0, Neighbour(5.0, 0.0), Neighbour(INF, 0.0))})
    d = SafetyShield().filter(parse_action('{"meta_action": "LANE_LEFT"}'), s)
    assert d.intervened
    assert d.action.meta_action in ("IDLE", "SLOWER")


def test_shield_blocks_lane_change_with_fast_car_approaching_from_behind():
    s = scene(lanes={2: LaneView(2, Neighbour(INF, 0.0), Neighbour(25.0, 10.0))})
    d = SafetyShield().filter(parse_action('{"meta_action": "LANE_RIGHT"}'), s)
    assert d.intervened


def test_shield_allows_safe_lane_change():
    d = SafetyShield().filter(parse_action('{"meta_action": "LANE_LEFT"}'), scene())
    assert not d.intervened
    assert d.action.meta_action == "LANE_LEFT"


def test_shield_rejects_lane_change_off_the_road():
    d = SafetyShield().filter(parse_action('{"meta_action": "LANE_LEFT"}'), scene(ego_lane=0))
    assert d.intervened


def test_shield_brakes_when_closing_in_on_lead_vehicle():
    s = scene(lanes={1: LaneView(1, Neighbour(20.0, -8.0), Neighbour(INF, 0.0))})
    for proposal in ("IDLE", "FASTER"):
        d = SafetyShield().filter(parse_action(f'{{"meta_action": "{proposal}"}}'), s)
        assert d.action.meta_action == "SLOWER", proposal


def test_shield_rejected_lane_change_still_brakes_if_needed():
    s = scene(lanes={1: LaneView(1, Neighbour(10.0, -5.0), Neighbour(INF, 0.0)),
                     0: LaneView(0, Neighbour(3.0, 0.0), Neighbour(INF, 0.0))})
    d = SafetyShield().filter(parse_action('{"meta_action": "LANE_LEFT"}'), s)
    assert d.action.meta_action == "SLOWER"
