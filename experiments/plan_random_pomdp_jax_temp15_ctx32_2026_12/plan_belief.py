"""Plan-relevant belief coordinates of a controlled HMM / POMDP.

Inputs only: joint operators K[a, o, i, j] = P(S'=j, O'=o | S=i, A=a), state reward r, discount,
and the distribution over first beliefs.  Solves optimal control by point-based value iteration,
which returns the optimal value function as a set of alpha-vectors (one per conditional plan:
alpha_p(s) = discounted return of plan p from latent state s).  The belief enters the choice of
plan only through <b, alpha_p - alpha_q>; the on-policy covariance of those differences gives an
ordered orthonormal set of belief directions with singular values in return units."""
import numpy as np

def predictive(K, b, a):
    """joint[n, o, j] = P(o, S'=j | b_n, a_n)."""
    return np.einsum("ni,noij->noj", b, K[a])

def step(K, b, a, u):
    joint = predictive(K, b, a); p = joint.sum(-1); o = (np.cumsum(p, 1) < u[:, None]).sum(1).clip(0, p.shape[1] - 1)
    nb = joint[np.arange(len(b)), o]; return nb / nb.sum(1, keepdims=True)

class Solver:
    def __init__(self, K, r, gamma, b0, p0, seed=0):
        self.K, self.r, self.g, self.b0, self.p0 = K, np.asarray(r, float), gamma, b0, p0
        self.A, self.O, self.S = K.shape[:3]; self.rng = np.random.default_rng(seed)
        self.G = np.zeros((1, self.S)); self.act = np.zeros(1, int)

    def plan(self, b):
        return (b @ self.G.T).argmax(1)

    def policy(self, b):
        return self.act[self.plan(b)]

    def rollout(self, n, T, eps=0.0, policy=None, keep=True):
        policy = policy or self.policy
        b = self.b0[self.rng.choice(len(self.p0), n, p=self.p0)]; out, ret = [], np.zeros(n)
        for t in range(T):
            if keep: out.append(b)
            ret += self.g ** t * (b @ self.r)
            a = policy(b); rnd = self.rng.random(n) < eps; a = np.where(rnd, self.rng.integers(self.A, size=n), a)
            b = step(self.K, b, a, self.rng.random(n))
        return (np.stack(out, 1) if keep else None), ret

    def backup(self, B):
        KG = np.einsum("aoij,mj->aoim", self.K, self.G)                              # (A,O,S,M)
        g = np.empty((len(B), self.A, self.S))
        for a in range(self.A):
            acc = np.zeros((len(B), self.S))
            for o in range(self.O):
                idx = (B @ KG[a, o]).argmax(1); acc += KG[a, o][:, idx].T
            g[:, a] = self.r + self.g * acc
        val = np.einsum("ns,nas->na", B, g); a = (val >= val.max(1, keepdims=True) - 1e-9).argmax(1)
        return g[np.arange(len(B)), a], a, val.max(1)

    def solve(self, B, tol=1e-7, iters=4000):
        prev = np.full(len(B), -np.inf)
        for i in range(iters):
            G, a, v = self.backup(B)
            _, keep = np.unique(np.round(G, 9), axis=0, return_index=True); self.G, self.act = G[keep], a[keep]
            if np.abs(v - prev).max() < tol: break
            prev = v
        return i

    def fit(self, n_points=600, rounds=3):
        B = self.b0
        for k in range(rounds):
            pts, _ = self.rollout(64, 200, eps=0.3 if k else 1.0)
            pts = np.unique(np.round(pts.reshape(-1, self.S), 4), axis=0)
            B = np.concatenate([self.b0, pts[self.rng.choice(len(pts), min(n_points, len(pts)), replace=False)]])
            self.solve(B)
        self.B = B; return self

def spectrum(sv, n=256, T=1024, warm=64):
    """On-policy covariance of the plan's alpha-vector, constants removed (they shift <b, alpha> by a number, not a direction)."""
    bel, _ = sv.rollout(n, T); bel = bel[:, warm:].reshape(-1, sv.S); al = sv.G[sv.plan(bel)]
    al = al - al.mean(1, keepdims=True); al = al - al.mean(0)
    sig, V = tangent_eig(al.T @ al / len(al)); return sig, V, bel.mean(0)

def tangent_eig(C):
    """Eigen-decomposition restricted to directions that sum to zero, so null directions cannot mix with the constant vector."""
    S = len(C); Q = np.linalg.svd(np.eye(S) - 1 / S)[0][:, : S - 1]
    w, U = np.linalg.eigh(Q.T @ C @ Q); order = np.argsort(-w)
    return np.sqrt(np.clip(w[order], 0, None)), (Q @ U[:, order]).T

def truncated_policy(sv, V, mean, k):
    """Acts on the first k coordinates only; the rest of the belief is replaced by its on-policy mean."""
    P = V[:k].T @ V[:k]
    return lambda b: sv.policy(mean + (b - mean) @ P)

def returns(sv, V, mean, n=4096, T=1500):
    out = {}
    state = sv.rng.bit_generator.state
    for k in range(len(V) + 1):
        sv.rng.bit_generator.state = state                                           # common random numbers
        out[k] = sv.rollout(n, T, policy=truncated_policy(sv, V, mean, k), keep=False)[1]
    cons = []
    for a in range(sv.A):
        sv.rng.bit_generator.state = state
        cons.append(sv.rollout(n, T, policy=lambda b, a=a: np.full(len(b), a), keep=False)[1].mean())
    full = out[len(V)]
    return {"constant": float(max(cons)), "by_k": [float(out[k].mean()) for k in out], "full_se": float(full.std(ddof=1) / np.sqrt(n)),
            "regret_by_k": [float((full - out[k]).mean()) for k in out], "regret_se": [float((full - out[k]).std(ddof=1) / np.sqrt(n)) for k in out]}

def from_hmm(T, E, r, init):
    """State-emitting controlled HMM: token of S' is emitted after the action-conditioned transition."""
    K = np.einsum("aij,jo->aoij", T, E); b0 = init[None] * E.T; p0 = b0.sum(1)
    return K, r, b0 / p0[:, None], p0

def analyse(K, r, b0, p0, gamma=0.99, seed=0, n_ret=4096):
    sv = Solver(K, r, gamma, b0, p0, seed).fit(); sig, V, mean = spectrum(sv)
    return sv, {"plans": int(len(sv.G)), "sigma": sig.tolist(), "directions": V.tolist(), "mean_belief": mean.tolist(), **returns(sv, V, mean, n=n_ret)}
