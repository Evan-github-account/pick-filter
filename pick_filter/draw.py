"""Draws picks into the camera image: a circle for a suction cup, two fingers and a bar for a gripper. Allowed picks are blue (darker = higher
score), the others grey."""
import cv2
import numpy as np

RAMP = np.array([[0xcc, 0xe3, 0xfd], [0x51, 0x9c, 0xed], [0x0e, 0x3d, 0x7e]], float)
GREY = (150, 150, 150)


def colour(score):
    return tuple(int(np.interp(score, (0, .5, 1), RAMP[:, k])) for k in range(3))


def project(p, K, T):
    """Points in the support frame -> pixels."""
    T = np.asarray(T, float).reshape(3, 4)
    c = (np.asarray(p, float) - T[:, 3]) @ T[:, :3]
    return np.stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]], -1)


def draw_picks(rgb, tool, picks, K, T, score=None, code=None, scale=2):
    """rgb (h, w, 3) uint8; picks as given to PickFilter.check, `code` as returned by it. tool.outline(pick) gives the lines to draw."""
    out = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    score, code = np.ones(len(picks)) if score is None else np.asarray(score), np.zeros(len(picks), int) if code is None else np.asarray(code)
    for n in np.lexsort((score, code == 0)):                        # allowed ones and high scores on top
        lines = [np.round(project(line, K, T) * scale * 16).astype(np.int32) for line in tool.outline(picks[n])]
        for c, t in (((255, 255, 255), 8), (GREY if code[n] else colour(score[n]), 4)):
            cv2.polylines(out, lines, False, c, t, cv2.LINE_AA, 4)
    return out
