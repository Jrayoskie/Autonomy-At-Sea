"""Regression tests for the COLREGS rules in yolo_detection.py (Rules 13, 14, 15 and 18)."""

import pytest

from yolo_detection import _generate_colregs_summary, get_colregs_action



# Another power-driven vessel has the same priority as us,
# so the action depends only on where it is (Rules 13, 14, 15).
@pytest.mark.parametrize("bearing, situation, action", [
    (0,    "HEAD_ON",                 "ALTER_STARBOARD"),  # Rule 14
    (5,    "HEAD_ON",                 "ALTER_STARBOARD"),  # edge of head-on
    (-5,   "HEAD_ON",                 "ALTER_STARBOARD"),  # edge of head-on
    (45,   "CROSSING_FROM_STARBOARD", "GIVE_WAY"),         # Rule 15: it's on our right, we give way
    (-45,  "CROSSING_FROM_PORT",      "STAND_ON"),         # Rule 15: it's on our left, it gives way
    (150,  "OVERTAKING_STARBOARD",    "STAND_ON"),         # Rule 13: it's overtaking us, it keeps clear
    (-150, "OVERTAKING_PORT",         "STAND_ON"),         # Rule 13
])
def test_power_vessel_situations(bearing, situation, action):
    result = get_colregs_action("Power Driven Vessel", bearing)
    assert result["situation"] == situation
    assert result["action"] == action



# Rule 18: these vessels have priority over a power-driven vessel,
# so we give way no matter where they are.
@pytest.mark.parametrize("vessel_type", [
    "Sailing Vessel",
    "Vessel Engaged In Fishing",
    "Vessel Not Under Command",
    "Vessel Restricted In Her Ability To Manoeuvre",
    "Vessel Constrained By Her Draught",
])
def test_higher_priority_vessels_always_give_way(vessel_type):
    # -45 is a crossing from port, where a power vessel would normally stand on
    result = get_colregs_action(vessel_type, -45)
    assert result["action"] == "GIVE_WAY"
    assert "Rule 18" in result["rule"]



def _detection(vessel_type, priority, bearing=10.0, confidence=0.9):
    """A fake YOLO detection with just the fields the summary reads."""
    return {
        "vessel_type": vessel_type,
        "colregs_priority": priority,
        "estimated_bearing_deg": bearing,
        "confidence": confidence,
    }


def test_summary_no_detections():
    summary = _generate_colregs_summary([])
    assert summary["action_required"] is False
    assert summary["message"] == "No vessels detected. Maintain course and speed."


def test_summary_give_way_to_sailboat():
    summary = _generate_colregs_summary([_detection("Sailing Vessel", 2, bearing=20.0)])
    assert summary["action_required"] is True
    assert summary["message"].startswith("GIVE WAY to Sailing Vessel")


def test_summary_names_the_highest_priority_vessel():
    summary = _generate_colregs_summary([
        _detection("Sailing Vessel", 2),
        _detection("Vessel Not Under Command", 5, bearing=-30.0),
    ])
    assert "Vessel Not Under Command" in summary["message"]
    assert len(summary["give_way_to"]) == 2


def test_summary_other_power_vessel_needs_no_action():
    summary = _generate_colregs_summary([_detection("Power Driven Vessel", 1)])
    assert summary["action_required"] is False


@pytest.mark.xfail(reason="Known issue: non-vessel objects have priority 0 and are "
                          "ignored, so an obstacle dead ahead gives no warning")
def test_summary_warns_about_obstacle_ahead():
    summary = _generate_colregs_summary([_detection("Non Vessel Object", 0, bearing=0.0)])
    assert summary["action_required"] is True