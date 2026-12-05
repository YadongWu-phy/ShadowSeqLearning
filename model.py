import math

import numpy as np

ENCODER_GAIN = 4.0      # lambda_e
HEADS, WIDTH = 4, 8     # attention heads, length of u


def support_bits(masks, N):
    """Binary vectors (B, N) of the supports; column i-1 is qubit i."""
    return ((np.asarray(masks)[:, None] >> np.arange(N)) & 1).astype(np.float32)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def one_hot(actions):
    out = np.zeros(actions.shape + (3,))
    np.put_along_axis(out, actions[..., None], 1, -1)
    return out


# ----------------------------------------------------------------------------- initialization
def init(N, L, hidden, rng, encoder):
    """Random initial parameters.  encoder=True adds the support encoder used for N=15."""
    G, T = (N - 1) // 2, 2 * L

    def glorot(n_out, n_in):
        a = math.sqrt(6 / (n_out + n_in))
        return rng.uniform(-a, a, (n_out, n_in)).astype(np.float32)

    P = dict(Mw1=glorot(hidden, N + 3 * G), Mh1=glorot(hidden, hidden), b1=np.zeros(hidden, np.float32),
             Mw2=glorot(hidden, hidden), Mh2=glorot(hidden, hidden), b2=np.zeros(hidden, np.float32),
             Mo=glorot(3 * G, hidden))
    if encoder:
        P["patch"] = np.zeros((T, G, 20, 3), np.float32)
        # Scores and values start as functions of the distance between site i and the centre of the
        # bond of gate (t, n), in units of the chain length.
        centre = 2 * np.arange(G)[None, :] + np.arange(T)[:, None] % 2 + 0.5
        rel = ((np.arange(N) - centre[..., None]) / (N - 1)).astype(np.float32)
        P["att_score"] = np.stack([2 * rel, -2 * rel, -3 * abs(rel), 0 * rel], axis=2)
        P["att_value"] = np.stack([rel, rel, abs(rel), rel * rel], axis=2)
        # A is drawn from a separate random stream, so that the stream used for sampling supports
        # and circuits during training is the same with and without the encoder.
        rng_A = np.random.Generator(rng.bit_generator.jumped())
        P["att_mix"] = rng_A.uniform(-0.8, 0.8, (T, G, HEADS + 1, WIDTH)).astype(np.float32)
        P["att_bias"] = np.zeros((T, G, WIDTH), np.float32)
        P["att_out"] = np.zeros((T, G, WIDTH, 3), np.float32)     # B = 0 and c = 0 at the start
    return P


def count_parameters(P):
    return sum(v.size for v in P.values())


# ----------------------------------------------------------------------------- support encoder
def _windows(x):
    """For every gate, the occupation of the four qubits (left neighbour, bond, right neighbour) as a
    number 0..15.  Returns two arrays (B, G): for the odd sublayers and for the even sublayers.
    The chain is padded with empty sites at both ends; bits 1 and 2 of the number are the bond."""
    N, G = x.shape[1], (x.shape[1] - 1) // 2
    padded = (x.astype(np.int32) @ (1 << np.arange(N)))[:, None] << 1
    return [(padded >> (2 * np.arange(G) + offset)) & 15 for offset in (0, 1)]


def _patch(P, windows, t):
    """c_{t,n}: one vector for the occupation of the bond plus one for the four-qubit window."""
    w = windows[t % 2]
    col = np.arange(w.shape[1])
    return P["patch"][t, col, (w >> 1) & 3] + P["patch"][t, col, 4 + w]


def _encode(P, x):
    """B u for all gates, shape (B, T, G, 3), and the quantities needed by the backward pass."""
    T, G, _, N = P["att_score"].shape
    score = P["att_score"].reshape(-1, N)
    e = np.exp(score - score.max(axis=1, keepdims=True))          # e^{s_i}, rescaled for each head
    v = P["att_value"].reshape(-1, N)
    norm = x @ e.T                                                 # sum over the occupied sites
    norm = np.where(norm > 0, norm, 1)
    heads = (x @ (e * v).T / norm).reshape(-1, T, G, HEADS)        # f^1 .. f^4
    density = np.broadcast_to((2 * x.mean(1) - 1)[:, None, None, None], heads.shape[:-1] + (1,))
    f = np.concatenate([heads, density], axis=-1)
    u = np.tanh(np.einsum("btgf,tgfm->btgm", f, P["att_mix"]) + P["att_bias"])
    return np.einsum("btgm,tgmc->btgc", u, P["att_out"]), (e, norm, f, u)


# ----------------------------------------------------------------------------- forward pass
def forward(P, x, T, mode, rng=None, actions=None, identity=None):
    """Generate one circuit for each row of x (support bits, shape (B, N)).

    mode      "sample"   draw every gate from its distribution (training)
              "greedy"   take the most probable gate (prediction)
              "teacher"  follow the given actions (B, T, G) (replay)
    identity  optional boolean array (T, G); the marked gates are set to I while the circuit is
              generated, so that the following sublayers are generated for the modified circuit
    Returns the actions (B, T, G) with values 0, 1, 2 and a cache for backward()."""
    B, N = x.shape
    G = P["Mo"].shape[0] // 3
    encoder = "patch" in P
    h1 = np.zeros((B, len(P["b1"])), np.float32)
    h2 = np.zeros_like(h1)
    token = np.zeros((B, G, 3), np.float32)
    token[:, :, 0] = 1                                    # identity on all bonds
    out = np.empty((B, T, G), np.int64)
    cache = dict(x=x, steps=[])
    if encoder:
        windows = _windows(x)
        context, cache["encoder"] = _encode(P, x)
    for t in range(T):
        u = np.concatenate([x, token.reshape(B, -1)], axis=1)
        a1 = sigmoid(h1 @ P["Mh1"].T + u @ P["Mw1"].T + P["b1"])
        a2 = sigmoid(h2 @ P["Mh2"].T + a1 @ P["Mw2"].T + P["b2"])
        z = (a2 @ P["Mo"].T).reshape(B, G, 3).astype(np.float64)
        if encoder:
            z = z + ENCODER_GAIN * (_patch(P, windows, t) + context[:, t])
        prob = np.exp(z - z.max(2, keepdims=True))
        prob /= prob.sum(2, keepdims=True)
        if mode == "sample":
            a = (rng.random((B, G, 1)) > np.cumsum(prob, axis=2)[:, :, :2]).sum(2)
        elif mode == "teacher":
            a = actions[:, t]
        elif mode == "greedy":
            a = prob.argmax(2)
        else:
            raise ValueError(mode)
        if identity is not None:
            a = np.where(identity[t], 0, a)
        out[:, t] = a
        cache["steps"].append((u, h1, a1, h2, a2, prob))
        h1, h2 = a1, a2
        token = np.zeros_like(token)
        np.put_along_axis(token, a[:, :, None], 1, axis=2)
    return out, cache


def probabilities(cache, t):
    """Gate probabilities (B, G, 3) of sublayer t from a forward pass."""
    return cache["steps"][t][-1]


# ----------------------------------------------------------------------------- backward pass
def backward(P, cache, dz):
    """Gradient of a loss with respect to all parameters.
    dz[t] has shape (B, G, 3) and is the derivative of the loss with respect to the logits of sublayer t."""
    x, steps = cache["x"], cache["steps"]
    B, N = x.shape
    grad = {k: np.zeros_like(P[k]) for k in ("Mw1", "Mh1", "b1", "Mw2", "Mh2", "b2", "Mo")}
    d1_next = d2_next = None                    # derivatives with respect to the pre-activations of step t+1
    for t in range(len(steps) - 1, -1, -1):
        u, h1_prev, h1, h2_prev, h2, _ = steps[t]
        do = dz[t].reshape(B, -1).astype(np.float32)
        grad["Mo"] += do.T @ h2
        dh2 = do @ P["Mo"]
        if d2_next is not None:
            dh2 = dh2 + d2_next @ P["Mh2"]
        d2 = dh2 * h2 * (1 - h2)
        grad["Mh2"] += d2.T @ h2_prev
        grad["Mw2"] += d2.T @ h1
        grad["b2"] += d2.sum(0)
        dh1 = d2 @ P["Mw2"]
        if d1_next is not None:
            dh1 = dh1 + d1_next @ P["Mh1"]
        d1 = dh1 * h1 * (1 - h1)
        grad["Mh1"] += d1.T @ h1_prev
        grad["Mw1"] += d1.T @ u
        grad["b1"] += d1.sum(0)
        d1_next, d2_next = d1, d2
    if "patch" not in P:
        return grad

    # c: every sample adds its derivative to the two entries it selected.
    windows = _windows(x)
    grad["patch"] = np.zeros_like(P["patch"])
    col = np.arange(windows[0].shape[1])
    for t, delta in enumerate(dz):
        w = windows[t % 2]
        np.add.at(grad["patch"][t], (col, (w >> 1) & 3), ENCODER_GAIN * delta)
        np.add.at(grad["patch"][t], (col, 4 + w), ENCODER_GAIN * delta)

    # B, a, A, and then the attention values v and scores s.
    e, norm, f, u = cache["encoder"]
    dy = ENCODER_GAIN * np.stack(dz, axis=1).astype(np.float32)           # derivative w.r.t. B u
    grad["att_out"] = np.einsum("btgm,btgc->tgmc", u, dy)
    du = (1 - u * u) * np.einsum("btgc,tgmc->btgm", dy, P["att_out"])
    grad["att_bias"] = du.sum(0)
    grad["att_mix"] = np.einsum("btgf,btgm->tgfm", f, du)
    df = np.einsum("btgm,tgfm->btgf", du, P["att_mix"])[..., :HEADS].reshape(B, -1)
    dv = (df / norm).T @ x * e
    # Derivative of the normalized weights: every value is counted relative to the head average f^h.
    mean_term = (df / norm * f[..., :HEADS].reshape(B, -1)).T @ x
    shape = P["att_score"].shape
    grad["att_value"] = dv.reshape(shape)
    grad["att_score"] = dv.reshape(shape) * P["att_value"] - (mean_term * e).reshape(shape)
    return grad


# ----------------------------------------------------------------------------- optimizer
class Adam:
    """Adam (beta1 = 0.9, beta2 = 0.999) with the norm of the whole gradient clipped at `clip`."""

    def __init__(self, P, lr, clip=1.0):
        self.m = {k: np.zeros_like(v) for k, v in P.items()}
        self.v = {k: np.zeros_like(v) for k, v in P.items()}
        self.t, self.lr, self.clip = 0, lr, clip

    def step(self, P, grad):
        norm = math.sqrt(sum(float((g ** 2).sum()) for g in grad.values()))
        scale = min(1.0, self.clip / (norm + 1e-12))
        self.t += 1
        for k in P:
            g = grad[k] * scale
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            m_hat = self.m[k] / (1 - 0.9 ** self.t)
            v_hat = self.v[k] / (1 - 0.999 ** self.t)
            P[k] -= (self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)


# ----------------------------------------------------------------------------- prediction and files
def generate(P, N, L, masks, batch=2048, identity=None):
    """One circuit (most probable gates) for each support.  Shape (B, 2L, G), gate codes 1, 2, 3.
    identity: optional boolean array (2L, G) of gates that are set to I (see forward()).
    No shadow norm is evaluated here."""
    masks = np.asarray(masks)
    parts = [forward(P, support_bits(masks[i:i + batch], N), 2 * L, "greedy", identity=identity)[0]
             for i in range(0, len(masks), batch)]
    return (np.concatenate(parts) + 1).astype(np.int8)


def save(path, P):
    np.savez(path, **P)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
