"""Crop roll of the UniGaze data normalisation."""

import math

import cv2
import numpy as np

from oscardp.stage06_2.unigaze_runner import crop_frame


def head(yaw, pitch=0., tilt=0.):
    """Head rotation in camera axes (x right, y down, z forward) from degrees about y, then x, then z."""
    return cv2.Rodrigues(np.radians([0., yaw, 0.]))[0] @ cv2.Rodrigues(np.radians([pitch, 0., 0.]))[0] \
        @ cv2.Rodrigues(np.radians([0., 0., tilt]))[0]


def roll_deg(R, center):
    forward = center / np.linalg.norm(center)
    down = np.array([0., 1., 0.]) - forward[1] * forward
    down /= np.linalg.norm(down)
    return math.degrees(math.atan2(np.cross(down, R[1]) @ forward, down @ R[1]))


def test_eth_roll_matches_gazelib_formula():
    hR, center = head(30, 10, 5), np.array([120., -80., 1500.])
    forward = center / np.linalg.norm(center)
    down = np.cross(forward, hR[:, 0])
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    right /= np.linalg.norm(right)
    assert np.allclose(crop_frame(hR, center, "eth"), np.stack([right, down, forward]))


def test_upright_equals_eth_without_tilt_and_stays_upright_at_profile():
    center = np.array([0., 0., 1500.])
    for yaw in (0, 30, 60):
        assert np.allclose(crop_frame(head(yaw), center, "upright"), crop_frame(head(yaw), center, "eth"))
    profile = head(88, tilt=10)
    assert abs(roll_deg(crop_frame(profile, center, "eth"), center)) > 45
    assert abs(roll_deg(crop_frame(profile, center, "upright"), center)) < 12
    R = crop_frame(profile, center, "upright")
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)


def test_auto_keeps_eth_roll_for_turned_faces_and_upright_at_profile():
    center = np.array([0., -600., 1500.])  # seen from below
    turned = head(55, pitch=-20, tilt=5)
    assert np.allclose(crop_frame(turned, center, "auto"), crop_frame(turned, center, "eth"))
    assert not np.allclose(crop_frame(turned, center, "upright"), crop_frame(turned, center, "eth"), atol=1e-2)
    ahead = np.array([0., 0., 1500.])
    for yaw in (85, 95):  # ear axis within 10° of the line of sight; past 90° ETH-XGaze turns the crop upside down
        profile = head(yaw, tilt=3)
        assert np.allclose(crop_frame(profile, ahead, "auto"), crop_frame(profile, ahead, "upright"))
    assert abs(roll_deg(crop_frame(head(95), ahead, "eth"), ahead)) > 150
    mid = crop_frame(head(70, tilt=10), ahead, "auto")  # 20°: halfway, still a rotation
    assert np.allclose(mid @ mid.T, np.eye(3)) and np.isclose(np.linalg.det(mid), 1)
