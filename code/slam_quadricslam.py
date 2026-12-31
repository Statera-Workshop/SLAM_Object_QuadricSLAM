"""
QuadricSLAM - dual quadrics from object detections as landmarks (Nicholson, Milford, Suenderhauf, IEEE RA-L 2019).

Idea: a landmark is not a point but an ellipsoid. In DUAL form (the set of its tangent planes) an ellipsoid is a 4x4 matrix Q*, and its
image in a camera P is the dual conic C* = P Q* P^T. The 2D box of a detector must touch the outline of that conic.
  1. Start value: every side of a 2D box, seen from its camera, is a plane that touches the object: plane^T Q* plane = 0. With three or more
     views this is a linear system for the 10 numbers of Q* (solved by SVD).
  2. Q* is written as centre, rotation and three radii, so that it always stays an ellipsoid.
  3. All camera poses and all ellipsoids are optimised together: odometry factors between cameras, box factors between cameras and objects.
Input here: noisy odometry and noisy 2D boxes with known object identity (simulated detector, some boxes missing).
"""
import numpy as np
from scipy.sparse import lil_matrix
from slam_core import camera, exp_so3, levenberg, log_so3, look_at


def dual_quadric(q):
    """9 parameters (centre, rotation vector, log radii) -> 4x4 dual quadric."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = exp_so3(q[3:6]), q[:3]
    return T @ np.diag([*np.exp(2 * q[6:9]), -1.]) @ T.T


def box_of(Q, R, p, K):
    """Bounding box (u0, v0, u1, v1) of the projected outline of a dual quadric."""
    P = K @ np.c_[R.T, -R.T @ p]
    C = P @ Q @ P.T
    C = C / C[2, 2]
    du, dv = np.sqrt(max(C[0, 2] ** 2 - C[0, 0], 1e-9)), np.sqrt(max(C[1, 2] ** 2 - C[1, 1], 1e-9))
    return np.array([C[0, 2] - du, C[1, 2] - dv, C[0, 2] + du, C[1, 2] + dv])


def init_quadric(views, K):
    """Step 1: tangent planes of all box sides -> Q* by SVD, then the nearest ellipsoid."""
    A = []
    c0 = np.mean([p for _, p, _ in views], 0)
    for R, p, b in views:
        P = K @ np.c_[R.T, -R.T @ (p - c0)]
        for line in ([1, 0, -b[0]], [0, 1, -b[1]], [1, 0, -b[2]], [0, 1, -b[3]]):
            x = P.T @ np.array(line, float)
            x = x / np.linalg.norm(x[:3])
            A.append([x[0] ** 2, 2 * x[0] * x[1], 2 * x[0] * x[2], 2 * x[0] * x[3], x[1] ** 2, 2 * x[1] * x[2], 2 * x[1] * x[3], x[2] ** 2, 2 * x[2] * x[3], x[3] ** 2])
    v = np.linalg.svd(np.array(A))[2][-1]
    Q = np.array([[v[0], v[1], v[2], v[3]], [v[1], v[4], v[5], v[6]], [v[2], v[5], v[7], v[8]], [v[3], v[6], v[8], v[9]]])
    Q = Q / -Q[3, 3]
    c = -Q[:3, 3]
    w, V = np.linalg.eigh(Q[:3, :3] + np.outer(c, c))
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    return np.r_[c + c0, log_so3(V), .5 * np.log(np.clip(w, .05 ** 2, 1.5 ** 2))]


def simulate(seed, n=60):
    """Camera path around a table of 12 objects, odometry with noise and drift, noisy 2D boxes."""
    rng = np.random.RandomState(seed)
    K, wh = camera(300., (640, 480))
    gt = []
    for a in np.linspace(0, 4 * np.pi, n):
        r = 4.2 + .5 * np.sin(2.3 * a)
        p = np.array([r * np.cos(a), r * np.sin(a), 1.8 + .4 * np.sin(1.7 * a)])
        gt.append((look_at(p, [.5 * np.cos(a * .7), .5 * np.sin(a * .7), .5]), p))
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    obj = [np.r_[rr * np.cos(a), rr * np.sin(a), rng.uniform(.3, .9), rng.uniform(-.6, .6, 3), np.log(rng.uniform(.15, .4, 3))] for a, rr in zip(ang, np.tile([.7, 1.8, 1.4], 4))]
    bias = np.r_[rng.normal(0, .004, 3), rng.normal(0, .008, 3)]
    odo = []
    for (Ra, pa), (Rb, pb) in zip(gt[:-1], gt[1:]):
        odo.append((Ra.T @ Rb @ exp_so3(rng.normal(0, .01, 3) + bias[:3]), Ra.T @ (pb - pa) + rng.normal(0, .02, 3) + bias[3:]))
    obs = []
    for i, (R, p) in enumerate(gt):
        for j, q in enumerate(obj):
            if (R.T @ (q[:3] - p))[2] < .5 or rng.rand() < .1:
                continue
            b = box_of(dual_quadric(q), R, p, K)
            if b[0] > 0 and b[1] > 0 and b[2] < wh[0] and b[3] < wh[1]:
                obs.append((i, j, b + rng.normal(0, 1.5, 4)))
    return K, gt, obj, odo, obs


def run(seed):
    K, gt, obj, odo, obs = simulate(seed)
    dead = [gt[0]]
    for dR, dp in odo:
        dead.append((dead[-1][0] @ dR, dead[-1][1] + dead[-1][0] @ dp))
    n = len(gt)
    Q = np.array([init_quadric([(*dead[i], b) for i, j_, b in obs if j_ == j], K) for j in range(len(obj))])

    def split(x):                                # small pose changes around the dead-reckoned path, then the quadrics
        d = np.r_[np.zeros(6), x[:6 * (n - 1)]].reshape(n, 6)
        return [(R @ exp_so3(a[:3]), p + a[3:]) for (R, p), a in zip(dead, d)], x[6 * (n - 1):].reshape(-1, 9)

    def residuals(x):                            # step 3: odometry factors, box factors (in units of their noise) and a weak prior on the radii
        T, q = split(x)
        r = []
        for (Ra, pa), (Rb, pb), (dR, dp) in zip(T[:-1], T[1:], odo):
            r += [log_so3(dR.T @ Ra.T @ Rb) / .012, (Ra.T @ (pb - pa) - dp) / .025]
        Qs = [dual_quadric(a) for a in q]
        for i, j, b in obs:
            r.append((box_of(Qs[j], *T[i], K) - b) / 1.5)
        r.append((q[:, 6:] - np.log(.25)).ravel() * .3)
        return np.concatenate(r)
    # which residual depends on which unknown (makes the numerical Jacobian cheap)
    m = 6 * (n - 1) + 4 * len(obs) + 3 * len(obj)
    S = lil_matrix((m, 6 * (n - 1) + 9 * len(obj)), dtype=int)
    for i in range(n - 1):
        for k in (i - 1, i):
            if k >= 0:
                S[6 * i:6 * i + 6, 6 * k:6 * k + 6] = 1
    o = 6 * (n - 1)
    for a, (i, j, _) in enumerate(obs):
        if i:
            S[o + 4 * a:o + 4 * a + 4, 6 * (i - 1):6 * i] = 1
        S[o + 4 * a:o + 4 * a + 4, 6 * (n - 1) + 9 * j:6 * (n - 1) + 9 * j + 9] = 1
    for j in range(len(obj)):
        S[m - 3 * len(obj) + 3 * j:m - 3 * len(obj) + 3 * j + 3, 6 * (n - 1) + 9 * j + 6:6 * (n - 1) + 9 * j + 9] = 1
    x = levenberg(residuals, np.r_[np.zeros(6 * (n - 1)), Q.ravel()], S.toarray())
    T, q = split(x)
    G = [p for _, p in gt]
    e = np.linalg.norm(q[:, :3] - np.array(obj)[:, :3], axis=1)
    return [p for _, p in T], G, dict(reference=[p for _, p in dead], objects=len(obj), box_observations=len(obs), median_object_centre_error_m=float(np.median(e)), median_centre_error_at_start_m=float(np.median(np.linalg.norm(Q[:, :3] - np.array(obj)[:, :3], axis=1))))
