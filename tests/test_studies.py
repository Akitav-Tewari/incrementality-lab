"""Every study runs end to end at a tiny size."""
from lab import studies as T


def test_studies_run_small():
    assert T.study_power(500)["n_per_arm"] > 0
    assert T.study_cuped(5, n_per_arm=5_000)["variance_ratio"] > 0
    assert T.study_holdout(2, n=100_000)["reps"] == 2
    g = T.study_geo(2, groups=20)
    assert set(g["power"].index) == {14, 28, 42}
    d = T.study_did(2, 19)
    assert set(d["mc"]) == {"clean", "trending", "staggered"}
