"""Regression tests for LLM-Maritime's COLREGS status labels (perception/status)."""

import pytest

from perception.status.classify_status import classify_colregs_status
from perception.status.colregs_status import ColregsStatus, status_priority


# LLM-Maritime's detector classes (from data.yaml):
# 0 sailboat, 1 power boat, 2 large commercial vessel, 3 small craft, 4 non-vessel obstacle
@pytest.mark.parametrize("class_id, expected", [
    (0, "Sailing"),
    (1, "Power-driven"),
    (2, "Power-driven"),
    (3, "Power-driven"),
    (4, None),          # obstacles get no COLREGS status
    (99, "Unknown"),    # a class the model doesn't have
])
def test_class_id_maps_to_status(class_id, expected):
    assert classify_colregs_status({"class_id": class_id}) == expected



def test_missing_class_id_is_unknown():
    # A detection with no class_id at all should not crash
    assert classify_colregs_status({}) == "Unknown"


def test_rule_18_priority_order():
    # Rule 18: NUC > RAM > CBD > Fishing > Sailing > Power-driven
    # (a lower number means more right of way)
    assert (status_priority["NUC"]
            < status_priority["RAM"]
            < status_priority["CBD"]
            < status_priority["Fishing"]
            < status_priority["Sailing"]
            < status_priority["Power-driven"])


def test_unknown_has_no_priority():
    # We can't apply Rule 18 to a vessel we couldn't classify
    assert ColregsStatus.UNKNOWN.value not in status_priority