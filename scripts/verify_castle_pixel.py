"""Verify pixel (400,203) on the original Sceaux run.
Run from the gaussian-splatting root using python - < verify_castle_pixel.py.
CPU reference for this centered pinhole camera and black background only.
Tests all centers instead of emulating CUDA tile bounds or float32 arithmetic.
"""

import numpy as np, json
from scipy.spatial.transform import Rotation
from plyfile import PlyData
from utils.sh_utils import eval_sh

a = PlyData.read("output/sceaux/point_cloud/iteration_7000/point_cloud.ply")["vertex"]
cam = json.load(open("output/sceaux/cameras.json"))[0]
R = np.array(cam["rotation"]).T
C = np.array(cam["position"])
f = np.array([cam["fx"], cam["fy"]])


def cols(names):
    return np.stack([a[k] for k in names], axis=-1).astype(float)


def attr(prefix, n):
    return cols([prefix + "_" + str(i) for i in range(n)])


D = cols("xyz") - C
P = D @ R.T
z = P[:, 2]
xy = P[:, :2] / z[:, None]
uv = xy * f + [479.5, 353.5]
J = np.zeros((len(z), 2, 3))
J[:, 0, 0] = J[:, 1, 1] = 1
J[:, :, 2] = -xy
J *= f[None, :, None] / z[:, None, None]
B = (
    Rotation.from_quat(attr("rot", 4)[:, [1, 2, 3, 0]]).as_matrix()
    * np.exp(attr("scale", 3))[:, None, :]
)
A = J @ R @ B
S = A @ A.transpose(0, 2, 1) + 0.3 * np.eye(2)
d = uv - [400, 203]
power = -0.5 * np.einsum("ni,nij,nj->n", d, np.linalg.inv(S), d)
alpha = np.minimum(0.99, np.exp(power) / (1 + np.exp(-a["opacity"].astype(float))))
idx = np.where((alpha >= 1 / 255) & (z > 0.2))[0]
idx = idx[z[idx].argsort()]
sh = np.concatenate(
    [attr("f_dc", 3)[idx, :, None], attr("f_rest", 45)[idx].reshape(-1, 3, 15)], 2
)
col = np.maximum(
    0, eval_sh(3, sh, D[idx] / np.linalg.norm(D[idx], axis=-1, keepdims=True)) + 0.5
)
T = 1
rgb = np.zeros(3)
log = []
for i, c in zip(idx, col):
    if T * (1 - alpha[i]) < 1e-4:
        break
    log.append((i, z[i], alpha[i], T, T * alpha[i], *c))
    rgb += T * alpha[i] * c
    T *= 1 - alpha[i]
print(len(log), T, rgb, rgb * 255)
print(np.round(np.array(log)[:5], 5))
print(np.round(np.array(sorted(log, key=lambda x: -x[4]))[:3], 5))
from PIL import Image

assert cam["img_name"] == "100_7100.JPG"
actual = Image.open("output/sceaux/test/ours_7000/renders/00000.png").getpixel(
    (400, 203)
)
expected = tuple(np.floor(np.clip(rgb, 0, 1) * 255 + 0.5).astype(int))
assert actual == expected, (actual, expected)
print("Matched official render:", actual)
