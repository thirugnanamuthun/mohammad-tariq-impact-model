"""
The Mohammad Tariq Model
Physics-Informed b-Plane Screening and Machine Learning Evaluation
for Short-Term Asteroid Impact Probability

Author : N. Thirugnanamuthu (Mechanical Engineer, Independent Researcher, Data Scientist)

Pipeline
  1. RK4 N-body Monte Carlo engine (Sun + Earth + Jupiter)
  2. State Transition Matrix (STM) -> b-plane geometry
  3. Analytic Gaussian b-plane impact probability (with gravitational focusing)
  4. Residual neural network (pure NumPy, hand-written back-propagation)
  5. Baselines, 5-fold cross-validation, bootstrap confidence intervals
  6. Real-data domain-shift check against NASA/JPL CAD + Sentry

Usage (command line):
    python tariq_model.py --scenarios 2000 --mc 100 --real
Usage (Colab / Jupyter): run the file as a cell; with no arguments the
default configuration below (2000 scenarios, 100 paths, real-data check) is used.
"""
import sys

# Notebook / no-argument default configuration (same settings as the reported experiment)
if len(sys.argv) == 1 or "ipykernel" in sys.modules:
    sys.argv = ["tariq", "--scenarios", "2000", "--mc", "100", "--real"]

import argparse, json, math, os, time
import numpy as np

MODEL_NAME = "Mohammad Tariq"
AU_KM = 1.495978707e8
DAY_S = 86400.0
KMS_TO_AUD = DAY_S / AU_KM
R_EARTH_KM = 6371.0
ATMOSPHERE_KM = 100.0
R_IMPACT_KM = R_EARTH_KM + ATMOSPHERE_KM


def _gm(km3s2):
    return km3s2 * DAY_S ** 2 / AU_KM ** 3


GM_SUN = _gm(1.32712440018e11)
GM_EARTH = _gm(3.986004418e5)
GM_JUP = _gm(1.26686534e8)
GM_EARTH_KM = 3.986004418e5
A_JUP = 5.2026
OMEGA_E = math.sqrt(GM_SUN)
OMEGA_J = math.sqrt(GM_SUN / A_JUP ** 3)
PHI_J = 1.3
SOFT2 = (500.0 / AU_KM) ** 2
T_ENC = 60.0
GRID = [(0.0, T_ENC - 3.0, 0.1), (T_ENC - 3.0, T_ENC - 1.0, 0.01), (T_ENC - 1.0, T_ENC + 1.0, 0.001)]


# ---------------- 1. Physics core ----------------
def earth_pos(t):
    w = OMEGA_E * t
    return np.array([math.cos(w), math.sin(w), 0.0])


def earth_vel(t):
    w = OMEGA_E * t
    return OMEGA_E * np.array([-math.sin(w), math.cos(w), 0.0])


def jup_pos(t):
    a = PHI_J + OMEGA_J * t
    return A_JUP * np.array([math.cos(a), math.sin(a), 0.0])


def deriv(x, t):
    r = x[:, :3]
    a = -GM_SUN * r / np.sum(r * r, axis=1, keepdims=True) ** 1.5
    for g, p in ((GM_EARTH, earth_pos(t)), (GM_JUP, jup_pos(t))):
        d = p - r
        a += g * d / (np.sum(d * d, axis=1, keepdims=True) + SOFT2) ** 1.5
    out = np.empty_like(x)
    out[:, :3] = x[:, 3:]
    out[:, 3:] = a
    return out


def rk4(x, t, h):
    k1 = deriv(x, t)
    k2 = deriv(x + 0.5 * h * k1, t + 0.5 * h)
    k3 = deriv(x + 0.5 * h * k2, t + 0.5 * h)
    k4 = deriv(x + h * k3, t + h)
    return x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def advance(x, ta, tb, dt, dmin=None):
    n = max(1, int(round(abs(tb - ta) / dt)))
    h = (tb - ta) / n
    t = ta
    for _ in range(n):
        xn = rk4(x, t, h)
        if dmin is not None:
            r0 = x[:, :3] - earth_pos(t)
            r1 = xn[:, :3] - earth_pos(t + h)
            seg = r1 - r0
            u = np.clip(-np.sum(r0 * seg, 1) / np.maximum(np.sum(seg * seg, 1), 1e-30), 0, 1)
            c = r0 + u[:, None] * seg
            np.minimum(dmin, np.linalg.norm(c, axis=1), out=dmin)
        x, t = xn, t + h
    return x


def forward(x, t_end=GRID[-1][1], dmin=None):
    for a, b, dt in GRID:
        if a >= t_end:
            break
        x = advance(x, a, min(b, t_end), dt, dmin)
    return x


def backward_from_encounter(x):
    x = advance(x, T_ENC, T_ENC - 1.0, 0.001)
    x = advance(x, T_ENC - 1.0, T_ENC - 3.0, 0.01)
    return advance(x, T_ENC - 3.0, 0.0, 0.1)


# ---------------- 2. STM -> b-plane geometry ----------------
def compute_stm(x0, t_end=T_ENC - 1.0):
    S = len(x0)
    eps = np.array([1e-6] * 3 + [1e-8] * 3)
    pert = np.repeat(x0[:, None, :], 13, axis=1)
    for j in range(6):
        pert[:, j, j] += eps[j]
        pert[:, 6 + j, j] -= eps[j]
    xf = forward(pert.reshape(-1, 6), t_end=t_end).reshape(S, 13, 6)
    phi = np.empty((S, 6, 6))
    for j in range(6):
        phi[:, :, j] = (xf[:, j] - xf[:, 6 + j]) / (2 * eps[j])
    return phi, xf[:, 12]


def bplane_geometry(phi, x_enc, sig_pos_km, sig_vel_kms, t=T_ENC - 1.0):
    S = len(phi)
    p0 = np.zeros((S, 6, 6))
    for i in range(3):
        p0[:, i, i] = (sig_pos_km / AU_KM) ** 2
        p0[:, i + 3, i + 3] = (sig_vel_kms * KMS_TO_AUD) ** 2
    P1 = phi @ p0 @ np.transpose(phi, (0, 2, 1))
    rp = x_enc[:, :3] - earth_pos(t)
    rv = x_enc[:, 3:] - earth_vel(t)
    r_km = np.linalg.norm(rp, axis=1) * AU_KM
    v_kms = np.linalg.norm(rv, axis=1) / KMS_TO_AUD
    v_inf = np.sqrt(np.maximum(v_kms ** 2 - 2 * GM_EARTH_KM / r_km, 0.04))
    h = np.linalg.norm(np.cross(rp, rv), axis=1) * AU_KM / KMS_TO_AUD
    b = h / v_inf
    vhat = rv / np.linalg.norm(rv, axis=1, keepdims=True)
    ref = np.where(np.abs(vhat[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = np.cross(vhat, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(vhat, e1)
    B = np.stack([e1, e2], axis=2)
    Bt = np.transpose(B, (0, 2, 1))
    tau = -np.sum(rp * rv, 1) / np.sum(rv * rv, 1)
    L = np.concatenate([Bt, tau[:, None, None] * Bt], axis=2)
    C2 = (L @ P1 @ np.transpose(L, (0, 2, 1))) * AU_KM ** 2
    w, V = np.linalg.eigh(C2)
    bvec = np.einsum("sik,si->sk", B, rp)
    bvec *= (b / np.maximum(np.linalg.norm(bvec, axis=1), 1e-30))[:, None]
    mu = np.einsum("sik,si->sk", V, bvec)
    return np.column_stack([b, v_inf, np.sqrt(np.clip(w[:, 1], 1e-4, None)),
                            np.sqrt(np.clip(w[:, 0], 1e-4, None)), mu[:, 1], mu[:, 0]])


def q_from_b(b, v):
    mp = GM_EARTH_KM / v ** 2
    return b ** 2 / (mp + np.sqrt(mp ** 2 + b ** 2))


def reff_km(v):
    return R_IMPACT_KM * np.sqrt(1.0 + 2.0 * GM_EARTH_KM / (R_IMPACT_KM * v ** 2))


try:
    from scipy.special import ndtr as _ndtr
except Exception:
    _erf = np.vectorize(math.erf, otypes=[float])

    def _ndtr(x):
        return 0.5 * (1.0 + _erf(np.asarray(x) / math.sqrt(2.0)))

_GLX, _GLW = np.polynomial.legendre.leggauss(400)


def linear_impact_prob(mu_maj, mu_min, s_maj, s_min, v_inf):
    R = reff_km(v_inf)[:, None]
    th = (math.pi / 2) * _GLX[None, :]
    x, ym = R * np.sin(th), R * np.cos(th)
    w = (math.pi / 2) * _GLW[None, :] * R * np.cos(th)
    sm, sn = s_maj[:, None], s_min[:, None]
    dens = np.exp(-0.5 * ((x - mu_maj[:, None]) / sm) ** 2) / (sm * math.sqrt(2 * math.pi))
    inner = _ndtr((ym - mu_min[:, None]) / sn) - _ndtr((-ym - mu_min[:, None]) / sn)
    return np.clip((dens * inner * w).sum(1), 0.0, 1.0)


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def make_features(G):
    b, v, smaj, smin, mumaj, mumin = (G[:, i] for i in range(6))
    q = q_from_b(b, v)
    p_lin = linear_impact_prob(mumaj, mumin, smaj, smin, v)
    X = np.column_stack([np.log10(b + 1), np.log10(q + 1), np.log10(v), np.log10(smaj), np.log10(smin),
                         np.clip(np.abs(mumaj) / (b + 1e-9), 0, 1), _logit(p_lin)])
    return X.astype(np.float64), p_lin, q


# ---------------- 3. Scenarios + Monte Carlo ----------------
def make_nominal_states(S, rng):
    xs = []
    while sum(len(a) for a in xs) < S:
        n = 2 * S
        v_inf = rng.uniform(3.0, 25.0, n)
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        e = rng.normal(size=(n, 3))
        e -= np.sum(e * u, 1, keepdims=True) * u
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        b_km = 10 ** rng.uniform(3.0, 6.0, n)
        pos = earth_pos(T_ENC) + (b_km / AU_KM)[:, None] * e
        vel = earth_vel(T_ENC) + (v_inf * KMS_TO_AUD)[:, None] * u
        x0 = backward_from_encounter(np.hstack([pos, vel]))
        r = np.linalg.norm(x0[:, :3], axis=1)
        ok = np.isfinite(x0).all(1) & (r > 0.3) & (r < 3.0)
        xs.append(x0[ok])
    return np.vstack(xs)[:S]


def _chunk(args):
    S, M, seed, path = args
    if path and os.path.exists(path):
        d = np.load(path)
        return {k: d[k] for k in d.files}
    rng = np.random.default_rng(seed)
    x0 = make_nominal_states(S, rng)
    sig_pos = 10 ** rng.uniform(3.0, 5.0, S)
    sig_vel = 10 ** rng.uniform(-4.5, -2.5, S)
    noise = rng.normal(size=(S, M, 6))
    noise[:, 0] = 0.0
    noise[..., :3] *= (sig_pos / AU_KM)[:, None, None]
    noise[..., 3:] *= (sig_vel * KMS_TO_AUD)[:, None, None]
    parts = (x0[:, None, :] + noise).reshape(-1, 6)
    dmin = np.full(len(parts), np.inf)
    t0 = time.time()
    forward(parts, dmin=dmin)
    t_mc = time.time() - t0
    dmin = dmin.reshape(S, M) * AU_KM
    t0 = time.time()
    phi, x_enc = compute_stm(x0)
    G = bplane_geometry(phi, x_enc, sig_pos, sig_vel)
    t_stm = time.time() - t0
    out = dict(G=G, y_p=(dmin < R_IMPACT_KM).mean(1).astype(np.float64),
               y_d=np.log10(dmin[:, 0] + 1.0), dmin=dmin.astype(np.float32),
               t=np.array([t_mc, t_stm, S], dtype=np.float64))
    if path:
        np.savez(path, **out)
    return out


def build_dataset(S, M, seed, workers=1, cache_dir=None, chunk=100, force=False):
    key = f"S{S}_M{M}_seed{seed}"
    full = os.path.join(cache_dir, f"dataset_{key}.npz") if cache_dir else None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    if full and os.path.exists(full) and not force:
        d = np.load(full)
        print(f"[data] loaded {full}", flush=True)
        return {k: d[k] for k in d.files}
    sizes = [chunk] * (S // chunk) + ([S % chunk] if S % chunk else [])
    jobs = [(sz, M, seed * 100003 + i + 1,
             os.path.join(cache_dir, f"chunk_{key}_{i}.npz") if cache_dir else None) for i, sz in enumerate(sizes)]
    t0, res = time.time(), []
    if workers > 1 and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(min(workers, len(jobs))) as pool:
            for i, r in enumerate(pool.imap(_chunk, jobs), 1):
                res.append(r)
                el = time.time() - t0
                print(f"[data] chunk {i}/{len(jobs)}  elapsed {el:.0f}s  ETA {el / i * (len(jobs) - i):.0f}s", flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            res.append(_chunk(j))
            el = time.time() - t0
            print(f"[data] chunk {i}/{len(jobs)}  elapsed {el:.0f}s  ETA {el / i * (len(jobs) - i):.0f}s", flush=True)
    out = {k: np.concatenate([r[k] for r in res]) for k in ("G", "y_p", "y_d", "dmin")}
    tt = np.array([r["t"] for r in res])
    out["t"] = np.array([tt[:, 0].sum(), tt[:, 1].sum(), tt[:, 2].sum()])
    print(f"[data] {S} scenarios x {M} paths  ({time.time() - t0:.0f}s)  impact-prob>0 : {(out['y_p'] > 0).mean() * 100:.1f}%", flush=True)
    if full:
        np.savez(full, **out)
    return out


# ---------------- 4. Residual NN (NumPy) ----------------
def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


class NumpyMLP:
    def __init__(self, n_in=7, hidden=64, seed=0):
        r = np.random.default_rng(seed)
        self.p = {"W1": r.normal(0, 1 / np.sqrt(n_in), (n_in, hidden)), "b1": np.zeros(hidden),
                  "W2": r.normal(0, 1 / np.sqrt(hidden), (hidden, hidden)), "b2": np.zeros(hidden),
                  "W3": r.normal(0, 0.01, (hidden, 2)), "b3": np.zeros(2)}
        self.mu, self.sd = np.zeros(n_in), np.ones(n_in)

    def forward(self, raw):
        P = self.p
        z = (raw - self.mu) / self.sd
        a1 = z @ P["W1"] + P["b1"]
        h1 = a1 * _sig(a1)
        a2 = h1 @ P["W2"] + P["b2"]
        h2 = a2 * _sig(a2)
        o = h2 @ P["W3"] + P["b3"]
        return raw[:, 6] + o[:, 0], raw[:, 1] + 0.5 * o[:, 1], (z, a1, h1, a2, h2)

    def loss(self, raw, p, yd, w_d=2.0, beta=0.3, grad=False):
        logit, logd, (z, a1, h1, a2, h2) = self.forward(raw)
        n = len(raw)
        r = logd - yd
        ar = np.abs(r)
        l = np.mean(np.logaddexp(0, logit) - p * logit) + w_d * np.mean(np.where(ar < beta, 0.5 * r * r / beta, ar - 0.5 * beta))
        if not grad:
            return l
        g_o = np.column_stack([(_sig(logit) - p) / n, 0.5 * w_d * np.where(ar < beta, r / beta, np.sign(r)) / n])
        P = self.p
        g = {"W3": h2.T @ g_o, "b3": g_o.sum(0)}
        s2 = _sig(a2)
        ga2 = (g_o @ P["W3"].T) * s2 * (1 + a2 * (1 - s2))
        g["W2"], g["b2"] = h1.T @ ga2, ga2.sum(0)
        s1 = _sig(a1)
        ga1 = (ga2 @ P["W2"].T) * s1 * (1 + a1 * (1 - s1))
        g["W1"], g["b1"] = z.T @ ga1, ga1.sum(0)
        return l, g

    def fit(self, X, p, yd, Xv, pv, ydv, epochs=300, lr=2e-3, wd=1e-3, bs=128, patience=60, seed=0):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        rng, t, best, best_p, wait = np.random.default_rng(seed), 0, np.inf, None, 0
        hist = {"epoch": [], "train": [], "val": []}
        for ep in range(1, epochs + 1):
            lr_e = lr * 0.5 * (1 + math.cos(math.pi * (ep - 1) / epochs))
            perm, tot = rng.permutation(len(X)), 0.0
            for i in range(0, len(X), bs):
                ix = perm[i:i + bs]
                l, g = self.loss(X[ix], p[ix], yd[ix], grad=True)
                t += 1
                for k in self.p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    upd = (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
                    self.p[k] -= lr_e * (upd + (wd * self.p[k] if k[0] == "W" else 0.0))
                tot += l * len(ix)
            vl = self.loss(Xv, pv, ydv)
            hist["epoch"].append(ep); hist["train"].append(tot / len(X)); hist["val"].append(vl)
            if vl < best - 1e-7:
                best, best_p, wait = vl, {k: a.copy() for k, a in self.p.items()}, 0
            else:
                wait += 1
                if wait > patience:
                    break
        self.p = best_p
        return hist

    def predict(self, raw):
        logit, logd, _ = self.forward(raw)
        return _sig(logit), 10 ** logd - 1.0

    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, **self.p)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls(n_in=len(d["mu"]), hidden=d["W1"].shape[1])
        net.p = {k: d[k] for k in net.p}
        net.mu, net.sd = d["mu"], d["sd"]
        return net


def _gradcheck():
    r = np.random.default_rng(1)
    net = NumpyMLP(7, 8, 1)
    net.p["W3"] = r.normal(0, 0.5, net.p["W3"].shape)
    X, p, yd = r.normal(size=(10, 7)), r.uniform(size=10), r.normal(size=10)
    _, g = net.loss(X, p, yd, grad=True)
    worst = 0.0
    for k in net.p:
        idx = tuple(0 for _ in net.p[k].shape)
        old = net.p[k][idx]
        net.p[k][idx] = old + 1e-6; lp = net.loss(X, p, yd)
        net.p[k][idx] = old - 1e-6; lm = net.loss(X, p, yd)
        net.p[k][idx] = old
        worst = max(worst, abs((lp - lm) / 2e-6 - g[k][idx]))
    return worst


# ---------------- 5. Baselines, CV, metrics ----------------
def auc_score(y_true, score):
    y_true = np.asarray(y_true).astype(bool)
    score = np.asarray(score, dtype=float)
    pos, neg = score[y_true], score[~y_true]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.concatenate([pos, neg]).argsort().argsort() + 1.0
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


EDGES = np.array([0, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0001])


def calib_bins(p_pred, p_true, min_n=3):
    which, out = np.digitize(p_pred, EDGES) - 1, []
    for b in range(len(EDGES) - 1):
        s = which == b
        if s.sum() >= min_n:
            out.append((p_pred[s].mean(), p_true[s].mean(), int(s.sum())))
    return out


def ece(p_pred, p_true):
    which, tot = np.digitize(p_pred, EDGES) - 1, 0.0
    for b in range(len(EDGES) - 1):
        s = which == b
        if s.any():
            tot += s.mean() * abs(p_pred[s].mean() - p_true[s].mean())
    return tot


def metrics(p_true, p_pred, ld_true, ld_pred):
    res = ld_true - ld_pred
    brier = float(np.mean((p_true - p_pred) ** 2))
    clim = float(np.mean((p_true - p_true.mean()) ** 2))
    risky = p_true >= 0.05
    pr = np.clip(p_pred, 1e-6, 1 - 1e-6)
    flag = p_pred >= 0.02
    return {"Brier": brier, "BSS": 1 - brier / max(clim, 1e-12), "p MAE": float(np.abs(p_true - p_pred).mean()),
            "logloss": float(-np.mean(p_true * np.log(pr) + (1 - p_true) * np.log(1 - pr))),
            "ECE": float(ece(p_pred, p_true)), "AUC(p>=5%)": float(auc_score(risky, p_pred)),
            "recall@2%": float((flag & risky).sum() / max(1, risky.sum())),
            "FPR@2%": float((flag & ~risky).sum() / max(1, (~risky).sum())),
            "d MAE (dex)": float(np.abs(res).mean()),
            "d R2": float(1 - (res ** 2).sum() / max(((ld_true - ld_true.mean()) ** 2).sum(), 1e-12))}


def fit_platt(z, y, iters=60):
    z = np.clip(z, -12, 12)
    A = np.column_stack([z, np.ones_like(z)])
    w0 = np.array([1.0, 0.0])
    lam = 1e-2

    def nll(w):
        return np.mean(np.logaddexp(0, A @ w) - y * (A @ w)) + 0.5 * lam * np.sum((w - w0) ** 2) / len(z)

    w = w0.copy()
    for _ in range(iters):
        p = _sig(A @ w)
        g = A.T @ (p - y) + lam * (w - w0)
        H = A.T @ (A * (p * (1 - p))[:, None]) + lam * np.eye(2) + 1e-8 * np.eye(2)
        step, t, f0 = np.linalg.solve(H, g), 1.0, nll(w)
        while nll(w - t * step) > f0 and t > 1e-4:
            t *= 0.5
        w = w - t * step
    return w


def cv_evaluate(X, p_lin, y_p, y_d, k=5, epochs=300, seed=0):
    n = len(X)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k)
    ld_lin = X[:, 1]
    oof = {"Analytic b-plane": [p_lin.copy(), ld_lin.copy()],
           "Analytic + Platt": [np.zeros(n), ld_lin.copy()],
           "Gradient boosting": [np.zeros(n), ld_lin.copy()],
           "Residual NN (ours)": [np.zeros(n), np.zeros(n)]}
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except Exception:
        HistGradientBoostingRegressor = None
        oof.pop("Gradient boosting")
    hist = None
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[j] for j in range(k) if j != f])
        r = rng.permutation(tr)
        nv = int(0.15 * len(r))
        va, tr2 = r[:nv], r[nv:]
        w = fit_platt(X[tr, 6], y_p[tr])
        oof["Analytic + Platt"][0][te] = _sig(w[0] * np.clip(X[te, 6], -12, 12) + w[1])
        if HistGradientBoostingRegressor is not None:
            gb = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=4, random_state=seed)
            gb.fit(X[tr], y_p[tr])
            oof["Gradient boosting"][0][te] = np.clip(gb.predict(X[te]), 0, 1)
        net = NumpyMLP(X.shape[1], seed=seed + f)
        hist = net.fit(X[tr2], y_p[tr2], y_d[tr2], X[va], y_p[va], y_d[va], epochs=epochs, seed=seed + f)
        pp, dd = net.predict(X[te])
        oof["Residual NN (ours)"][0][te] = pp
        oof["Residual NN (ours)"][1][te] = np.log10(dd + 1.0)
        print(f"[cv] fold {f + 1}/{k} done  (epochs run: {len(hist['epoch'])})", flush=True)
    return oof, hist


def bootstrap_ci(oof, y_p, y_d, B=1000, seed=0):
    rng, n = np.random.default_rng(seed), len(y_p)
    risky = y_p >= 0.05
    acc = {m: {"Brier": [], "p MAE": [], "AUC": []} for m in oof}
    delta = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        b = {}
        for m, (p, _) in oof.items():
            b[m] = np.mean((y_p[ix] - p[ix]) ** 2)
            acc[m]["Brier"].append(b[m])
            acc[m]["p MAE"].append(np.abs(y_p[ix] - p[ix]).mean())
            acc[m]["AUC"].append(auc_score(risky[ix], p[ix]))
        delta.append(b["Residual NN (ours)"] - b["Analytic b-plane"])
    ci = {m: {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in d.items()}
          for m, d in acc.items()}
    return ci, (float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5)))


# ---------------- 6. Charts ----------------
def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, plt, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path)
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import display
            display(fig)
    except Exception:
        pass
    plt.close(fig)
    print(f"[chart] {path}", flush=True)


def physics_report(D, X, outdir):
    plt = _plt()
    os.makedirs(outdir, exist_ok=True)
    y_p, y_d, dmin, G = D["y_p"], D["y_d"], D["dmin"], D["G"]
    lr = np.log10(R_IMPACT_KM)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"{MODEL_NAME} model - Physics Monte Carlo analysis  ({len(y_p)} scenarios x {dmin.shape[1]} paths)",
                 fontsize=14, weight="bold")
    a = ax[0, 0]
    a.hist(y_d, bins=40, color="#3b82f6", alpha=0.85)
    a.axvline(lr, color="red", ls="--", label=f"Earth+atmosphere = {R_IMPACT_KM:,.0f} km")
    a.set(title="Nominal closest-approach distance", xlabel="log10 d_min (km)", ylabel="scenarios"); a.legend()
    a = ax[0, 1]
    sc = a.scatter(10 ** y_d, y_p, s=14, c=np.log10(G[:, 2]), cmap="viridis", alpha=0.8)
    a.axvline(R_IMPACT_KM, color="red", ls="--")
    a.set(xscale="log", title="Impact probability vs nominal miss distance", xlabel="nominal d_min (km)",
          ylabel="Monte Carlo impact probability")
    fig.colorbar(sc, ax=a, label="log10 b-plane sigma_major (km)")
    a = ax[1, 0]
    sc = a.scatter(y_d, np.log10(G[:, 2]), c=y_p, cmap="inferno", s=18, vmin=0, vmax=max(0.05, y_p.max()))
    a.axvline(lr, color="cyan", ls="--")
    a.set(title="Risk map: miss distance vs uncertainty", xlabel="log10 nominal d_min (km)",
          ylabel="log10 b-plane sigma_major (km)")
    fig.colorbar(sc, ax=a, label="impact probability")
    a = ax[1, 1]
    i = int(np.argmax(y_p)) if y_p.max() > 0 else int(np.argmin(y_d))
    a.hist(np.log10(dmin[i] + 1.0), bins=40, color="#f97316", alpha=0.85)
    a.axvline(lr, color="red", ls="--", label="impact threshold")
    a.set(title=f"Monte Carlo cloud - riskiest scenario #{i}  (p = {y_p[i]:.3f})",
          xlabel="log10 d_min per path (km)", ylabel="paths"); a.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, plt, outdir, "tariq_physics_analysis.png")


def model_report(oof, y_p, y_d, hist, ci, outdir):
    plt = _plt()
    cols = {"Analytic b-plane": "#64748b", "Analytic + Platt": "#0ea5e9", "Gradient boosting": "#a855f7",
            "Residual NN (ours)": "#f97316"}
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle(f"{MODEL_NAME} model - 5-fold cross-validated accuracy ({len(y_p)} scenarios, out-of-fold)",
                 fontsize=14, weight="bold")
    for j, name in enumerate(["Analytic b-plane", "Residual NN (ours)"]):
        a = ax[0, j]
        a.scatter(y_p, oof[name][0], s=10, alpha=0.6, color=cols[name])
        a.plot([0, 1], [0, 1], "r--")
        m = metrics(y_p, oof[name][0], y_d, oof[name][1])
        a.set(title=f"{name}: Brier = {m['Brier']:.4f}, MAE = {m['p MAE']:.3f}", xlabel="Monte Carlo p", ylabel="predicted p")
    a = ax[0, 2]
    a.plot([0, 1], [0, 1], "r--", label="perfect")
    for name, (p, _) in oof.items():
        c = calib_bins(p, y_p)
        a.plot([x[0] for x in c], [x[1] for x in c], "o-", color=cols[name], label=name)
    a.set(title="Calibration", xlabel="mean predicted p", ylabel="mean MC p"); a.legend(fontsize=8)
    a = ax[1, 0]
    risky = y_p >= 0.05
    for name, (p, _) in oof.items():
        o = np.argsort(-p)
        tpr = np.cumsum(risky[o]) / max(1, risky.sum())
        fpr = np.cumsum(~risky[o]) / max(1, (~risky).sum())
        a.plot(fpr, tpr, color=cols[name], label=f"{name} (AUC {auc_score(risky, p):.3f})")
    a.plot([0, 1], [0, 1], "k--", alpha=0.4)
    a.set(title="Detecting risky objects (MC p >= 5%)", xlabel="false-positive rate", ylabel="true-positive rate"); a.legend(fontsize=8)
    a = ax[1, 1]
    names = list(oof)
    br = [np.mean((y_p - oof[n][0]) ** 2) for n in names]
    err = [[br[i] - ci[n]["Brier"][0] for i, n in enumerate(names)], [ci[n]["Brier"][1] - br[i] for i, n in enumerate(names)]]
    a.bar(range(len(names)), br, yerr=err, color=[cols[n] for n in names], capsize=4)
    a.set_xticks(range(len(names))); a.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=8)
    a.set(title="Brier score (lower is better, 95% bootstrap CI)", ylabel="Brier")
    a = ax[1, 2]
    a.plot(hist["epoch"], hist["train"], label="train loss"); a.plot(hist["epoch"], hist["val"], label="val loss")
    a.set(title="Training curves (last fold)", xlabel="epoch", ylabel="loss"); a.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, plt, outdir, "tariq_model_comparison.png")


def demo_report(net, outdir, workers, seed=999, n_cases=8, M=1500):
    D = build_dataset(n_cases, M, seed, workers=1)
    X, p_lin, _ = make_features(D["G"])
    p, d = net.predict(X)
    print(f"\n=== {MODEL_NAME}: Physics MC vs b-plane analytic vs residual NN (fresh scenarios) ===")
    print(f"{'case':>4} {'MC p':>9} {'analytic p':>11} {'NN p':>9} {'MC d_min km':>12} {'NN d_min km':>12}")
    for i in range(n_cases):
        print(f"{i:4d} {D['y_p'][i]:9.4f} {p_lin[i]:11.4f} {p[i]:9.4f} {10 ** D['y_d'][i]:12.0f} {d[i]:12.0f}")
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    w, xs = 0.27, np.arange(n_cases)
    ax[0].bar(xs - w, D["y_p"], w, label="Monte Carlo (N-body)", color="#3b82f6")
    ax[0].bar(xs, p_lin, w, label="analytic b-plane", color="#64748b")
    ax[0].bar(xs + w, p, w, label="residual NN", color="#f97316")
    ax[0].set(title="Impact probability - fresh scenarios", xlabel="case", ylabel="probability"); ax[0].legend()
    ax[1].bar(xs - w / 2, D["y_d"], w * 1.5, label="N-body nominal", color="#3b82f6")
    ax[1].bar(xs + w, np.log10(d + 1), w * 1.5, label="residual NN", color="#f97316")
    ax[1].axhline(np.log10(R_IMPACT_KM), color="red", ls="--", label="Earth impact threshold")
    ax[1].set(title="Closest approach - fresh scenarios", xlabel="case", ylabel="log10 d_min (km)"); ax[1].legend()
    fig.suptitle(f"{MODEL_NAME} model - physics vs neural network", weight="bold")
    fig.tight_layout()
    _save(fig, plt, outdir, "tariq_demo_comparison.png")


# ---------------- 7. Real data: NASA CAD + Sentry ----------------
def _http_json(url, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "tariq-impact-model/2.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        j = json.loads(r.read().decode())
    if cache_path:
        with open(cache_path, "w") as f:
            json.dump(j, f)
    return j


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def fetch_cad(date_min, date_max, dist_max_au, cache_dir):
    url = ("https://ssd-api.jpl.nasa.gov/cad.api?body=Earth&sort=date"
           f"&date-min={date_min}&date-max={date_max}&dist-max={dist_max_au}")
    j = _http_json(url, os.path.join(cache_dir, f"cad_{date_min}_{date_max}_{dist_max_au}.json"))
    return [dict(zip(j["fields"], r)) for r in j["data"]]


def fetch_sentry(cache_dir):
    j = _http_json("https://ssd-api.jpl.nasa.gov/sentry.api", os.path.join(cache_dir, "sentry_list.json"))
    return j["data"]


def real_features(dist_au, dmin_au, dmax_au, v_inf, rho):
    q = dist_au * AU_KM
    sig = np.maximum(np.maximum(dmax_au - dist_au, dist_au - dmin_au), 1e-9) * AU_KM / 3.0
    sig = np.maximum(sig, 1.0)
    mp = GM_EARTH_KM / v_inf ** 2
    b = np.sqrt(q ** 2 + 2 * mp * q)
    s_min = rho * sig
    p_lin = linear_impact_prob(b, np.zeros_like(b), sig, s_min, v_inf)
    X = np.column_stack([np.log10(b + 1), np.log10(q + 1), np.log10(v_inf), np.log10(sig), np.log10(s_min),
                         np.ones_like(b), _logit(p_lin)])
    return X, p_lin


def _spearman(a, b):
    try:
        from scipy.stats import spearmanr
        return float(spearmanr(a, b)[0])
    except Exception:
        ra, rb = a.argsort().argsort(), b.argsort().argsort()
        return float(np.corrcoef(ra, rb)[0, 1])


def real_data_experiment(net, G_train, outdir, cache_dir, date_min, date_max, dist_max_au):
    print("\n=== REAL DATA: NASA/JPL CAD + Sentry ===", flush=True)
    try:
        cad = fetch_cad(date_min, date_max, dist_max_au, cache_dir)
        sentry = fetch_sentry(cache_dir)
    except Exception as e:
        print(f"[real] NASA API error: {e}")
        return None
    print(f"[real] CAD close approaches: {len(cad)}   Sentry objects: {len(sentry)}")
    print("[real] CAD fields:", list(cad[0].keys()) if cad else None)
    print("[real] Sentry fields:", list(sentry[0].keys()) if sentry else None)
    dist = np.array([_f(r.get("dist")) for r in cad]); dmn = np.array([_f(r.get("dist_min")) for r in cad])
    dmx = np.array([_f(r.get("dist_max")) for r in cad]); vin = np.array([_f(r.get("v_inf")) for r in cad])
    des = np.array([str(r.get("des", "")).strip() for r in cad])
    ok = np.isfinite(dist) & np.isfinite(dmn) & np.isfinite(dmx) & np.isfinite(vin) & (vin > 0.5) & (dist > 0)
    dist, dmn, dmx, vin, des = dist[ok], dmn[ok], dmx[ok], vin[ok], des[ok]
    print(f"[real] usable approaches: {ok.sum()}")
    ip = {str(s.get("des", "")).strip(): _f(s.get("ip")) for s in sentry}
    sv = np.array([_f(s.get("v_inf")) for s in sentry]); sv = sv[np.isfinite(sv)]
    rho_train = float(np.median(G_train[:, 3] / G_train[:, 2]))
    print(f"[real] training median sigma_minor/sigma_major = {rho_train:.3f}")
    out = {"n_cad": int(ok.sum()), "n_sentry": len(sentry), "rho_train_median": rho_train, "per_rho": {}}
    plt = _plt()
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"{MODEL_NAME} model - real NASA data check", fontsize=14, weight="bold")
    a = ax[0, 0]
    a.hist(G_train[:, 1], bins=40, density=True, alpha=0.6, label="synthetic training v_inf", color="#3b82f6")
    a.hist(vin, bins=60, density=True, alpha=0.6, label=f"real CAD v_inf (n={len(vin)})", color="#f97316")
    if len(sv):
        a.hist(sv, bins=30, density=True, alpha=0.5, label=f"Sentry v_inf (n={len(sv)})", color="#10b981")
    a.set(title="Velocity coverage: training vs real", xlabel="v_inf (km/s)", ylabel="density"); a.legend(fontsize=8)
    out["vinf_in_training_range_pct"] = float(((vin >= 3) & (vin <= 25)).mean() * 100)
    print(f"[real] real v_inf inside training range 3-25 km/s: {out['vinf_in_training_range_pct']:.1f}%")
    a = ax[0, 1]
    a.hist(np.log10(dist * AU_KM), bins=50, color="#f97316", alpha=0.8)
    a.axvspan(3, 6, color="#3b82f6", alpha=0.12, label="training range of nominal miss")
    a.set(title="Real nominal miss distance", xlabel="log10 dist (km)", ylabel="approaches"); a.legend()
    axes = {0: ax[1, 0], 1: ax[1, 1]}
    for rho, c in [(0.01, "#0ea5e9"), (0.1, "#f97316"), (1.0, "#10b981")]:
        X, p_lin = real_features(dist, dmn, dmx, vin, rho)
        p_nn, _ = net.predict(X)
        res = {}
        for tag, pv in (("analytic", p_lin), ("NN", p_nn)):
            agg = {}
            for d_, p_ in zip(des, pv):
                agg[d_] = 1.0 - (1.0 - agg.get(d_, 0.0)) * (1.0 - p_)
            keys = [k for k in agg if k in ip and np.isfinite(ip[k]) and ip[k] > 0]
            if len(keys) < 5:
                res[tag] = {"n_matched": len(keys)}
                continue
            m = np.array([agg[k] for k in keys]); s = np.array([ip[k] for k in keys])
            lm, ls = np.log10(np.maximum(m, 1e-12)), np.log10(s)
            res[tag] = {"n_matched": len(keys), "spearman": _spearman(m, s),
                        "pearson_log": float(np.corrcoef(lm, ls)[0, 1]),
                        "median_log10_ratio(model/Sentry)": float(np.median(lm - ls)),
                        "within_1_dex_pct": float((np.abs(lm - ls) <= 1).mean() * 100)}
            if abs(rho - 0.1) < 1e-9:
                a = axes[0 if tag == "analytic" else 1]
                a.scatter(s, np.maximum(m, 1e-12), s=14, alpha=0.6, color=c)
                a.plot([1e-12, 1.0], [1e-12, 1.0], "r--")
                a.set(xscale="log", yscale="log", xlim=(1e-10, 1), ylim=(1e-12, 1.5),
                      title=f"{tag} vs NASA Sentry (rho=0.1, Spearman {res[tag]['spearman']:.2f})",
                      xlabel="Sentry cumulative impact probability", ylabel="model impact probability")
        out["per_rho"][str(rho)] = res
        print(f"[real] rho={rho}: " + json.dumps(res))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, plt, outdir, "tariq_real_data_check.png")
    return out


# ---------------- 8. Main ----------------
def _fmt_table(rows, ci, dci):
    cols = ["Brier", "BSS", "p MAE", "ECE", "AUC(p>=5%)", "recall@2%", "FPR@2%", "d MAE (dex)"]
    md = ["| Method | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    csv = ["method," + ",".join(cols) + ",Brier_lo,Brier_hi,AUC_lo,AUC_hi"]
    for name, m in rows.items():
        cells = [f"{m[c]:.4f}" if c != "d MAE (dex)" else f"{m[c]:.3f}" for c in cols]
        b, au = ci[name]["Brier"], ci[name]["AUC"]
        cells[0] += f" [{b[0]:.4f}, {b[1]:.4f}]"
        cells[4] += f" [{au[0]:.3f}, {au[1]:.3f}]"
        md.append(f"| {name} | " + " | ".join(cells) + " |")
        csv.append(name + "," + ",".join(f"{m[c]:.6f}" for c in cols) + f",{b[0]:.6f},{b[1]:.6f},{au[0]:.6f},{au[1]:.6f}")
    md.append(f"\nPaired Brier difference (NN - analytic), 95% CI: [{dci[0]:.5f}, {dci[1]:.5f}]")
    return "\n".join(md), "\n".join(csv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=2000)
    ap.add_argument("--mc", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="tariq_report")
    ap.add_argument("--drive", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--phys-only", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--real-date-min", default="1990-01-01")
    ap.add_argument("--real-date-max", default="2100-12-31")
    ap.add_argument("--real-dist-max", default="0.05")
    a, _ = ap.parse_known_args()
    if a.quick:
        a.scenarios, a.mc, a.epochs, a.folds = 300, 60, 150, 3
    base = "."
    if a.drive:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            base = "/content/drive/MyDrive/tariq_model"
        except Exception as e:
            print(f"[drive] unavailable ({e}); using local folder")
    cache_dir, outdir = os.path.join(base, "cache"), os.path.join(base, a.out)
    os.makedirs(outdir, exist_ok=True)
    print(f"[setup] workers={a.workers}  cache={cache_dir}  out={outdir}", flush=True)
    D = build_dataset(a.scenarios, a.mc, a.seed, a.workers, cache_dir, force=a.force)
    X, p_lin, q_lin = make_features(D["G"])
    y_p, y_d = D["y_p"], D["y_d"]
    n, M = len(y_p), D["dmin"].shape[1]
    t_mc, t_stm = D["t"][0] / D["t"][2], D["t"][1] / D["t"][2]
    t0 = time.time(); make_features(D["G"][:min(n, 500)]); t_lin = (time.time() - t0) / min(n, 500)
    noise_floor = float(np.mean(y_p * (1 - y_p)) / M)
    print(f"[info] MC noise floor on Brier ~ {noise_floor:.5f}  (p resolution = 1/{M})")
    physics_report(D, X, outdir)
    if a.phys_only:
        return
    print(f"[check] gradient check max abs error = {_gradcheck():.2e}")
    oof, hist = cv_evaluate(X, p_lin, y_p, y_d, a.folds, a.epochs, a.seed)
    rows = {m: metrics(y_p, p, y_d, ld) for m, (p, ld) in oof.items()}
    ci, dci = bootstrap_ci(oof, y_p, y_d)
    md, csv = _fmt_table(rows, ci, dci)
    print(f"\n=== {a.folds}-fold cross-validated results (out-of-fold, n={n}) ===\n{md}\n")
    open(os.path.join(outdir, "paper_table.md"), "w").write(md)
    open(os.path.join(outdir, "paper_table.csv"), "w").write(csv)
    model_report(oof, y_p, y_d, hist, ci, outdir)
    rng = np.random.default_rng(a.seed + 77)
    perm = rng.permutation(n); nv = int(0.15 * n)
    net = NumpyMLP(X.shape[1], seed=a.seed)
    net.fit(X[perm[nv:]], y_p[perm[nv:]], y_d[perm[nv:]], X[perm[:nv]], y_p[perm[:nv]], y_d[perm[:nv]],
            epochs=a.epochs, seed=a.seed)
    net.save(os.path.join(outdir, "tariq_model_v2.npz"))
    t0 = time.time(); net.predict(X); t_nn = (time.time() - t0) / n
    speed = {"MC N-body (s/scenario)": t_mc, "STM + b-plane analytic (s/scenario)": t_stm + t_lin,
             "NN inference only (s/scenario)": t_nn, "speedup analytic vs MC": t_mc / (t_stm + t_lin),
             "MC paths per scenario": M}
    print("=== Speed ===\n" + json.dumps(speed, indent=1))
    real = None
    if a.real:
        real = real_data_experiment(net, D["G"], outdir, cache_dir, a.real_date_min, a.real_date_max, a.real_dist_max)
    demo_report(net, outdir, a.workers)
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump({"config": vars(a), "n_scenarios": n, "mc_noise_floor_brier": noise_floor,
                   "metrics": rows, "bootstrap_ci": ci, "paired_brier_delta_ci": dci,
                   "speed": speed, "real": real}, f, indent=1, default=float)
    print(f"\n[done] results -> {outdir}/")


if __name__ == "__main__":
    main()
