import numpy as np

from oscardp.stage06_1.scene3d import (choose_anchor, frame_sets, has_table, partner, pick_keyframes,
                                      place_by_prior, ransac_plane, register)


def test_ransac_finds_a_near_horizontal_plane_among_clutter():
    rng = np.random.default_rng(0)
    plane = np.c_[rng.uniform(-1, 1, (400, 2)), np.full(400, 0.75)]
    clutter = rng.uniform(-1, 1, (150, 3))
    (n, p0), inliers = ransac_plane(np.r_[plane, clutter], np.array([0., 0., 1.]), rng, tol=0.01)
    assert inliers >= 400 and n[2] > 0.99 and abs(p0[2] - 0.75) < 0.01


def test_keyframes_prefer_frames_with_a_mapped_face():
    shot_list = [{"shot_id": "s", "start_frame": 0, "end_frame": 90, "start_s": 0., "end_s": 3.75}]
    faces = {("s", "t"): {"frames": [{"frame_index": i} for i in range(25, 70)]}}
    picked = pick_keyframes(shot_list, faces, 2)
    assert [f["frame_index"] for f in picked] == [30, 60]


def face(character, frames, h=100):
    return {"character": character, "frames": [{"frame_index": f, "bbox_xywh": [0, 0, h, h]} for f in frames]}


def test_anchor_is_the_shot_with_most_located_characters_and_sets_pair_it_with_every_shot():
    faces = {("a", "1"): face("M", [10]), ("b", "1"): face("M", [20]), ("b", "2"): face("T", [20]),
             ("c", "1"): face("T", [30])}
    frames = [{"shot_id": s, "frame_index": f, "key": f"{s}_{f}"} for s, f in (("a", 10), ("b", 20), ("c", 30))]
    assert choose_anchor(frames, faces) == "b"
    sets = frame_sets(frames, "b")
    assert [(f["set"], f["key"]) for f in sets] == [("b", "b_20"), ("a", "b_20"), ("a", "a_10"), ("c", "b_20"),
                                                     ("c", "c_30")]


def test_partner_is_the_nearest_other_subject_with_ties_to_the_closer_shot_size():
    order = ["s1", "s2", "s3", "s4"]
    subject = {"s1": "M", "s2": "T", "s3": "M", "s4": "D"}
    heads = {"M": 0, "T": 0, "D": 0}
    assert partner("s1", order, subject, {"s1": 100, "s2": 120, "s3": 100, "s4": 100}, heads) == "T"
    assert partner("s3", order, subject, {"s1": 100, "s2": 300, "s3": 100, "s4": 110}, heads) == "D"
    assert partner("s3", order, subject, {"s1": 100, "s2": 100, "s3": 100, "s4": 100}, heads) == "T"


def test_prior_turns_the_camera_about_the_subject_onto_the_partner_line():
    up = np.array([0., 0., 1.])
    L, P = np.array([0., 0., 1.2]), np.array([3., 0., 1.2])
    # level camera at (0, -1.5, 1.2) looking +y at L: the wrong side (the partner is along +x)
    R = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    center = np.array([0., -1.5, 1.2])
    x = R @ (L - center)
    cam = {"shot_id": "s", "key": "s_1", "frame_index": 1, "R": R, "t": -R @ center, "K": np.eye(3)}
    view = {"cams": [cam], "obs": [{"shot_id": "s", "character": "L", "key": "s_1", "head_cam": x}]}
    (out,) = place_by_prior(view, "s", "L", "P", {"L": L, "P": P}, up)
    assert np.allclose(out["R"] @ (L - out["center"]), x)
    v = out["center"] - L
    assert abs(np.linalg.norm(v) - 1.5) < 1e-9 and abs(v[2]) < 1e-9
    assert abs(np.degrees(np.arctan2(v[1], v[0]))) < 1e-6  # on the line from L toward P


def test_table_needs_dining_objects():
    shots = [{"shot_id": "a", "objects": [{"label": "basement worktable"}, {"label": "wooden beams"}]},
             {"shot_id": "b", "objects": [{"label": "wood dining table with plates"}]},
             {"shot_id": "c", "objects": [{"label": "plate of pasta"}]}]
    assert has_table({"shots": shots}, {"a"}) == (False, ["basement worktable"])
    assert has_table({"shots": shots}, {"b"})[0]
    assert has_table({"shots": shots}, {"a", "c"})[0]


def test_a_single_seen_from_behind_its_partner_goes_to_the_prior():
    up = np.array([0., -1., 0.])  # OpenCV axes: y down
    D, M = np.array([0., 0., 2.]), np.array([0., 0.5, 4.])
    anchor_cam = {"shot_id": "a", "up": up, "center": np.zeros(3)}
    obs = [{"shot_id": "a", "character": "D", "head": D}, {"shot_id": "a", "character": "M", "head": M}]

    def view(center):
        return {"cams": [anchor_cam, {"shot_id": "s", "up": up, "center": np.array(center, float)}],
                "obs": obs + [{"shot_id": "s", "character": "D", "head": D + [0.05, 0., 0.]}]}
    front = register({"s": view([0.3, 0., 3.5])}, "a", {}, set())["s"]  # beside M, facing D
    side = register({"s": view([1.5, 0., 2.2])}, "a", {}, set())["s"]  # off to D's side, still in front
    behind = register({"s": view([0.1, 0., 0.])}, "a", {}, set())["s"]  # at the anchor, behind D
    assert front["placement"] == side["placement"] == "vggt" and behind["placement"] == "prior"
    assert front["side_deg"] < 15 and 60 < side["side_deg"] < 90 and behind["side_deg"] > 150
