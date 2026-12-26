import numpy as np
import pytest

from metadrive.scenario.parse_object_state import parse_full_trajectory, parse_object_state


def _track(x):
    """
    Build a track whose object is at the given x coordinates
    """
    n = len(x)
    position = np.zeros((n, 3))
    position[:, 0] = x
    state = dict(position=position, heading=np.zeros(n), velocity=np.zeros((n, 2)), valid=np.ones(n, dtype=bool))
    return dict(state=state, metadata=dict())


@pytest.mark.parametrize("x, length", [([0, 1, 2, 3], 4), ([0, 1, 2, 500, 501], 3), ([0, 500, 501], 1)])
def test_trajectory_ends_at_the_last_state(x, length):
    """
    The trajectory is cut before a jump and ends where parse_object_state() puts the last state
    """
    track = _track(x)
    trajectory = parse_full_trajectory(track)
    last_state = parse_object_state(track, -1, check_last_state=True)

    assert len(trajectory) == length
    np.testing.assert_array_equal(trajectory[-1], last_state["position"])
