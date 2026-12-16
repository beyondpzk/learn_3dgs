"""CPU teaching renderer: shared geometry, six cameras, color fit, rigid editing.

Synthetic data only. No pose/geometry optimization, SH, densification, tiles,
shadows, or physical simulation. All image contributions use one global depth
order per camera (the center-depth approximation).
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'scene_lab'
WIDTH, HEIGHT = 192, 128
FOCAL = 115.0
K = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1.]])
TRUE_COLORS = np.array([[.42, .51, .59], [.24, .30, .25], [.90, .12, .06]])


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def transform(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def rig_cameras():
    """Camera-to-ego: world/ego z up; camera x right, y down, z forward."""
    poses = []
    for yaw in np.arange(6) * np.pi / 3:
        forward = np.array([np.cos(yaw), np.sin(yaw), 0.])
        right = np.cross(forward, [0, 0, 1.])
        down = np.array([0, 0, -1.])
        R = np.column_stack([right, down, forward])
        poses.append(transform(R, .6 * forward + [0, 0, 1.5]))
    return poses


def scene():
    centers, covs, groups, opacity = [], [], [], []
    def add(p, scales, group, alpha=.82):
        centers.append(p)
        covs.append(np.diag(np.asarray(scales)**2))
        groups.append(group)
        opacity.append(alpha)
    # Colored soft patches stand in for buildings and ground, not surfaces.
    for angle in np.arange(24) * 2 * np.pi / 24:
        for z in [.45, 1.25, 2.05, 2.85]:
            add([7 * np.cos(angle), 7 * np.sin(angle), z], [.48, .48, .48], 0)
    for x in np.arange(-6, 6.1, .6):
        for y in np.arange(-6, 6.1, .6):
            add([x, y, -.08], [.28, .28, .045], 1, .92)
    bg = tuple(np.array(a) for a in (centers, covs, groups, opacity))
    # A deliberately abstract car in its own local coordinates.
    centers, covs, groups, opacity = [], [], [], []
    for x in [-.7, 0, .7]:
        for y in [-.28, .28]:
            add([x, y, 0], [.48, .25, .26], 2, .94)
    add([-.1, 0, .35], [.48, .34, .24], 2, .94)
    actor = tuple(np.array(a) for a in (centers, covs, groups, opacity))
    return bg, actor


def place_actor(actor, R, p, scale=1.):
    mu, cov, group, opacity = actor
    return (scale * mu @ R.T + p,
            scale**2 * np.einsum('ij,njk,lk->nil', R, cov, R),
            group.copy(), opacity.copy())


def assemble(bg, actor, t):
    moved = place_actor(actor, rz(np.pi / 2 + .2 * t), [4, -1.2 + 2.4*t, .55])
    return tuple(np.concatenate([a, b]) for a, b in zip(bg, moved))


def composite_weights(data, T_wc):
    """Return per-pixel linear RGB group weights for fixed geometry/opacity."""
    mu, cov, group, opacity = data
    T_cw = np.linalg.inv(T_wc)
    R = T_cw[:3, :3]
    camera_mu = mu @ R.T + T_cw[:3, 3]
    camera_cov = np.einsum('ij,njk,lk->nil', R, cov, R)
    weights = np.zeros((HEIGHT, WIDTH, 3))
    transmission = np.ones((HEIGHT, WIDTH))
    for i in np.argsort(camera_mu[:, 2]):
        X, Y, Z = camera_mu[i]
        if Z <= .8:
            continue
        uv = np.array([FOCAL*X/Z + WIDTH/2, FOCAL*Y/Z + HEIGHT/2])
        # Stabilize off-screen covariance, as a rasterizer engineering approximation.
        xz = np.clip(X/Z, -1.3*WIDTH/(2*FOCAL), 1.3*WIDTH/(2*FOCAL))
        yz = np.clip(Y/Z, -1.3*HEIGHT/(2*FOCAL), 1.3*HEIGHT/(2*FOCAL))
        J = np.array([[FOCAL/Z, 0, -FOCAL*xz/Z],
                      [0, FOCAL/Z, -FOCAL*yz/Z]])
        cov2 = J @ camera_cov[i] @ J.T + .3 * np.eye(2)
        # Three-sigma conservative rectangle; infinite tail is truncated.
        radius = 3 * np.sqrt(np.linalg.eigvalsh(cov2).max())
        x0, x1 = max(0, int(np.floor(uv[0]-radius))), min(WIDTH, int(np.ceil(uv[0]+radius))+1)
        y0, y1 = max(0, int(np.floor(uv[1]-radius))), min(HEIGHT, int(np.ceil(uv[1]+radius))+1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        delta = np.stack([xx-uv[0], yy-uv[1]], axis=-1)
        exponent = np.einsum('...i,ij,...j->...', delta, np.linalg.inv(cov2), delta)
        alpha = np.where(exponent <= 9, np.minimum(.99, opacity[i] * np.exp(-.5*exponent)), 0)
        trans = transmission[y0:y1, x0:x1]
        weights[y0:y1, x0:x1, group[i]] += trans * alpha
        trans *= 1-alpha
    return weights


def render_views(data, rig, T_we, colors):
    return [np.einsum('hwg,gc->hwc', composite_weights(data, T_we @ T_ec), colors) for T_ec in rig]


def panel(views, caption):
    canvas = Image.new('RGB', (3*WIDTH, 2*(HEIGHT+23)+28), '#edf1f5')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), caption, fill='#15354a')
    for c, rgb in enumerate(views):
        x, y = (c%3)*WIDTH, 28+(c//3)*(HEIGHT+23)
        canvas.paste(Image.fromarray(np.uint8(255*np.clip(rgb, 0, 1))), (x, y))
        draw.text((x+6, y+HEIGHT+4), f'camera {c} / yaw {60*c} deg', fill='#15354a')
    return canvas


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bg, actor = scene()
    rig = rig_cameras()
    data = assemble(bg, actor, 0.)
    # Train only shared group colors from synthetic first-time camera images.
    train_W = np.concatenate([composite_weights(data, p).reshape(-1, 3) for p in rig])
    train_rgb = np.einsum('ng,gc->nc', train_W, TRUE_COLORS)
    learned, _, rank, _ = np.linalg.lstsq(train_W, train_rgb, rcond=None)
    assert rank == 3, 'Each color group must be observed independently.'
    assert np.allclose(learned, TRUE_COLORS, atol=1e-10)
    new_ego = transform(rz(.12), [.3, -.2, 0])
    novel = render_views(data, rig, new_ego, learned)
    target = render_views(data, rig, new_ego, TRUE_COLORS)
    novel_error = float(np.max(np.abs(np.asarray(novel)-np.asarray(target))))
    assert novel_error < 1e-10
    panel(novel, 'Novel ego pose / fitted shared RGB / fixed true geometry').save(OUT/'novel_views.png')
    # Rig identity: relative camera poses remain fixed under ego motion.
    rig_error = max(float(np.max(np.abs(np.linalg.inv(new_ego@rig[0])@(new_ego@p)
                                         - np.linalg.inv(rig[0])@p))) for p in rig)
    assert rig_error < 1e-12
    # Rotation and scale have analytical consequences independent of rendering.
    R = rz(np.pi/2)
    p = np.array([4., 0, 0])
    dummy = (np.array([[1., 0, 0]]), np.array([np.diag([4., 1, .25])]), np.array([2]), np.array([.9]))
    moved = place_actor(dummy, R, p, 2)
    assert np.allclose(moved[0][0], [4, 2, 0])
    assert np.allclose(moved[1][0], np.diag([4., 16, 1]))
    # Exercise actual rasterizer on a known center pixel and compare hand math.
    layers = (np.array([[0., 0, 2], [0, 0, 4]]),
              np.array([np.eye(3)*.01, np.eye(3)*.01]), np.array([0, 1]), np.array([.6, .5]))
    pixel_W = composite_weights(layers, np.eye(4))[HEIGHT//2, WIDTH//2]
    rgb = pixel_W @ np.array([[1., 0, 0], [0, 0, 1], [0, 0, 0]])
    assert np.allclose(rgb, [.6, 0, .2])
    # New motion states use the same learned colors; no re-fitting per frame.
    frames = []
    for t in np.linspace(0, 1, 13):
        views = render_views(assemble(bg, actor, t), rig, np.eye(4), learned)
        frames.append(panel(views, f'One shared world state / t = {t:.2f} s'))
    frames[0].save(OUT/'six_views_start.png')
    frames[-1].save(OUT/'six_views_end.png')
    frames[0].save(OUT/'six_camera_motion.gif', save_all=True, append_images=frames[1:], duration=130, loop=0)
    checks = dict(description='Synthetic teaching experiment; known geometry, only three shared RGB groups fitted.',
                  learned_colors=learned.tolist(), color_max_error=float(np.max(np.abs(learned-TRUE_COLORS))),
                  novel_pose_max_error=novel_error, rig_relative_pose_max_error=rig_error,
                  rigid_scale_checks=True, occlusion_center_rgb=rgb.tolist(),
                  cameras=6, animation_frames=len(frames), real_reconstruction=False)
    (OUT/'checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps(checks, indent=2))

if __name__ == '__main__':
    main()
