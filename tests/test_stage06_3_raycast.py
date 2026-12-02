import numpy as np

from oscardp.stage06_3.raycast import Scene, label_ray, segments_of, smooth


def scene():
    # x east, y north, z up; Michelle and Teddy face each other across a table centred at x = 0.6
    return Scene({"units_per_metre": 1.0, "up": [0, 0, 1],
                  "people": {"MICHELLE": {"head": [0, 0, 1.2]}, "TEDDY": {"head": [1.2, 0, 1.2]},
                             "DON": {"head": [0.6, -0.8, 1.2]}},
                  "table": {"centre": [0.6, 0, 0.75]}, "plates": {"MICHELLE": [0.3, 0, 0.75], "TEDDY": [0.9, 0, 0.75]},
                  "shots": {}})


def test_rays_go_to_the_nearest_person_or_the_table_and_otherwise_away_in_the_lookers_frame():
    s, me = scene(), np.array([0, 0, 1.2])
    assert label_ray(s, "MICHELLE", me, np.array([1., 0, 0]))[0] == "TEDDY"
    assert label_ray(s, "MICHELLE", me, np.array([0.6, -0.8, 0]) / 1.0)[0] == "DON"
    assert label_ray(s, "MICHELLE", me, np.array([0.3, 0, -0.45]))[0] == "TABLE"
    assert label_ray(s, "MICHELLE", me, np.array([0.2, 0, 1.]))[0] == "AWAY:UP"
    # facing east, the looker's right is south (−y): Don's side
    assert label_ray(s, "MICHELLE", me, np.array([0, 1., 0]))[0] == "AWAY:LEFT"
    assert label_ray(s, "MICHELLE", me, np.array([-0.2, -1., 0]))[0] == "AWAY:RIGHT"


def test_smoothing_and_segments_split_at_gaps():
    assert smooth(["A", "A", "B", "A", "A"], 5) == ["A"] * 5
    frames = [{"frame_index": i, "label": "TEDDY", "angle": 5., "track_id": "t"} for i in (0, 1, 2, 10, 11)]
    segs = segments_of(frames)
    assert [(s["target"], s["frames"]) for s in segs] == [("TEDDY", 3), ("TEDDY", 2)]
