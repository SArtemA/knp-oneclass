import numpy as np
import pytest

from knp_oneclass.simulation import simulate


def test_reset_and_rounding():
    x = np.array([[0], [1], [0.1249996], [0.375], [1]])
    np.testing.assert_array_equal(simulate([[7]], x, 4, [10]), [0, 2, 0, 1, 2])


def test_legacy_window_and_fusion():
    x = [[1], [0]]
    np.testing.assert_array_equal(simulate([[1]], x, 12, 1, legacy_cpu=True), [11, 0])
    np.testing.assert_array_equal(simulate([[1]], x, 12, 1), [12, 0])
    np.testing.assert_array_equal(simulate([[1]] * 2, x, 6, [1, 1], fusion=True), [11, 0])


@pytest.mark.parametrize(
    "w,x,t,h",
    [
        ([[-1]], [[1]], 2, 1),
        ([[256]], [[1]], 2, 1),
        ([[1]], [[np.nan]], 3, 1),
        ([[1]], [[1]], 0, 1),
        ([[1]], [[1]], 3, [0]),
        ([[1]], [[1]], 3, [1, 1]),
        ([[1]], [[1.1]], 2, 1),
    ],
)
def test_invalid(w, x, t, h):
    with pytest.raises(ValueError):
        simulate(w, x, t, h)


def test_batches_and_schedule():
    x = np.tile([[0.5, 0.25], [1, 0], [0, 0]], (100, 1))
    np.testing.assert_array_equal(simulate([[5, 5]], x, 8, [10]), np.tile([2, 4, 0], 100))


def test_float32_half_spike_boundary():
    x = np.array([[0.868421]], dtype=np.float32)
    np.testing.assert_array_equal(simulate([[1]], x, 19, [1]), [17])


def test_runner_rounding_float32():
    from knp_oneclass.simulation import spike_counts

    x = np.array([[0.1249995], [0.3750005]], dtype=np.float32)
    np.testing.assert_array_equal(simulate([[1]], x, 4, [1]), spike_counts(x, 4).ravel())
