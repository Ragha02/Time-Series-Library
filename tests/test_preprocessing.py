import numpy as np

from timeseries_ad.preprocessing import make_windows, window_scores_to_point_scores


def test_make_windows_assigns_anomalous_label_if_any_point_is_anomalous():
    values = np.arange(20, dtype=np.float32).reshape(10, 2)
    labels = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)

    windows, window_labels = make_windows(values, labels, window_size=4, stride=2)

    assert windows.shape == (4, 4, 2)
    assert window_labels.tolist() == [1, 1, 0, 0]


def test_window_scores_to_point_scores_averages_overlaps():
    scores = np.array([1.0, 3.0, 5.0], dtype=np.float32)
    point_scores = window_scores_to_point_scores(scores, total_points=8, window_size=4, stride=2)

    expected = np.array([1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 5.0, 5.0], dtype=np.float32)
    np.testing.assert_allclose(point_scores, expected)
