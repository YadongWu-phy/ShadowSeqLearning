"""Train one gate-sequence generator by reinforcement learning (Algorithm 1 of the Supplementary Material).

    python train.py 9 odd 17          # N=9,  L=4, odd support sizes, seed 17   (about 4 minutes)
    python train.py 15 even 29        # N=15, L=6, even support sizes, seed 29  (about 1.5 hours)

The result is written to runs/N9_L4/odd_17/ (change with --out):
    best.npz          parameters with the lowest validation value
    validation.csv    validation value every N_val steps
    summary.json      number of evaluations, step and value of the saved model

One training step:
  1. Sample N_s supports: the size k uniformly from the allowed sizes, then the support uniformly from
     the training supports of this size.  Sample N_a circuits from the generator for each support.
  2. Evaluate the shadow norm C of each circuit.  The reward is
         r = -log(C)/k - eta_g * n_SWAP .
  3. Advantage of a circuit: its reward minus the mean reward of the other N_a - 1 circuits of the same
     support, divided by a running root-mean-square of the advantages.
  4. Memory: for each support keep the circuit with the largest reward found so far.  Draw N_r entries
     and compute the gradient of the cross-entropy loss of their circuits.
  5. Update the parameters with the policy gradient, the gradient of the entropy term (coefficient
     beta) and lambda_r times the cross-entropy gradient.
Every N_val steps one circuit is generated for each validation support with the most probable gates.
The validation value is alpha = C^(1/k) averaged over the supports of each k and then over k, without
the SWAP penalty.  The parameters are saved when this value is lower than all previous ones.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import model
import supports
from shadow_cost import log_cost

LAYERS = {9: 4, 15: 6}             # number of layers L for each N; the circuit has T = 2L sublayers
STEPS = {9: 15000, 15: 150000}     # N_step
HIDDEN = 320                       # hidden units in each RNN layer
N_S, N_A = 4, 8                    # supports per step, circuits per support
ETA_G = 3e-4                       # weight of the SWAP penalty
BETA_0 = 0.015                     # initial entropy coefficient; beta decreases linearly to zero
N_R, LAMBDA_R = 24, 0.5            # replay batch and weight of the cross-entropy gradient
N_VAL = 625                        # steps between two validations
LEARNING_RATE = 1e-3               # times 0.3 after 60% of the steps and times 0.1 after 85%


def train(N, parity, seed, out, steps=None, eta=ETA_G):
    L = LAYERS[N]
    T = 2 * L
    steps = steps or STEPS[N]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit("%s already contains a finished run" % out)

    # Supports.  pools[i] contains the training supports of size ks[i].
    train_set, val_set = supports.split(N, parity)
    ks = np.array(supports.sizes(N, parity))
    k_train, k_val = supports.size_of(train_set), supports.size_of(val_set)
    pools = [train_set[k_train == k] for k in ks]

    rng = np.random.default_rng(seed)
    P = model.init(N, L, HIDDEN, rng, encoder=(N == 15))
    opt = model.Adam(P, LEARNING_RATE)
    print("N=%d, L=%d, %s k, seed %d: %d parameters, %d training and %d validation supports"
          % (N, L, parity, seed, model.count_parameters(P), len(train_set), len(val_set)), flush=True)

    memory = {}                    # support -> (penalized log C, actions) of its best circuit
    order = []                     # supports in the order in which they entered the memory
    ms_adv = 0.0                   # running mean square of the advantages
    n_train = n_val = 0            # number of shadow-norm evaluations
    best, best_step, records = float("inf"), 0, []
    start = time.time()

    for step in range(1, steps + 1):
        progress = (step - 1) / steps
        opt.lr = LEARNING_RATE * (1 if progress < 0.60 else (0.3 if progress < 0.85 else 0.1))
        beta = BETA_0 * (1 - progress)

        # 1. supports and circuits
        ids = rng.integers(len(pools), size=N_S)
        masks = np.repeat([rng.choice(pools[i]) for i in ids], N_A)
        k = np.repeat(ks[ids], N_A)
        actions, cache = model.forward(P, model.support_bits(masks, N), T, "sample", rng)

        # 2. reward.  cost = log C + eta k n_SWAP, so that r = -cost/k.  Action 1 is SWAP.
        n_swap = (actions == 1).reshape(N_S * N_A, -1).sum(1)
        cost = log_cost(N, masks, actions + 1) + eta * k * n_swap
        n_train += len(masks)
        r = (-cost / k).reshape(N_S, N_A)

        # 3. advantage with the mean of the other circuits as the baseline
        adv = ((N_A * r - r.sum(1, keepdims=True)) / (N_A - 1)).ravel()
        scale = 1.0 if step == 1 else max(0.02, np.sqrt(ms_adv))
        ms_adv = 0.99 * ms_adv + 0.01 * np.mean(adv ** 2) if step > 1 else np.mean(adv ** 2)

        # Derivative of the loss with respect to the logits of every sublayer:
        # policy gradient  -adv * d log p(action)  plus  beta * d(-entropy).
        dz = []
        for t in range(T):
            prob = model.probabilities(cache, t)
            logp = np.log(prob + 1e-20)
            g = (adv / scale)[:, None, None] * (prob - model.one_hot(actions[:, t]))
            g += beta * prob * (logp - (logp * prob).sum(2, keepdims=True))
            dz.append(g / (N_S * N_A))
        grad = model.backward(P, cache, dz)

        # 4. memory and replay
        for i, m in enumerate(masks):
            m = int(m)
            if m not in memory:
                order.append(m)
            if m not in memory or cost[i] < memory[m][0] - 1e-10:
                memory[m] = float(cost[i]), actions[i].copy()
        n_replay = min(N_R, len(order))
        chosen = [order[i] for i in rng.choice(len(order), n_replay, replace=False)]
        stored = np.stack([memory[m][1] for m in chosen])
        _, replay = model.forward(P, model.support_bits(chosen, N), T, "teacher", actions=stored)
        dz = [(model.probabilities(replay, t) - model.one_hot(stored[:, t])) / n_replay for t in range(T)]
        replay_grad = model.backward(P, replay, dz)

        # 5. update
        opt.step(P, {key: grad[key] + LAMBDA_R * replay_grad[key] for key in P})

        # validation and choice of the saved parameters
        if step % N_VAL == 0:
            circuits = model.generate(P, N, L, val_set)
            alpha = np.exp(log_cost(N, val_set, circuits) / k_val)
            n_val += len(val_set)
            by_k = {"k%d" % size: float(alpha[k_val == size].mean()) for size in ks}
            mean_alpha = float(np.mean(list(by_k.values())))
            flat = circuits.reshape(len(val_set), -1)
            records.append(dict(step=step, training_evaluations=n_train, validation_evaluations=n_val,
                                validation_alpha=mean_alpha, **by_k,
                                swap=float((flat == 2).sum(1).mean()), iswap=float((flat == 3).sum(1).mean())))
            if mean_alpha < best:
                best, best_step = mean_alpha, step
                model.save(out / "best.npz", P)
            with open(out / "validation.csv", "w", newline="") as f:
                w = csv.DictWriter(f, records[0])
                w.writeheader()
                w.writerows(records)
            if step % (10 * N_VAL) == 0 or step in (N_VAL, steps):
                print("step %6d  validation alpha %.5f  best %.5f at step %d  (%.0f s)"
                      % (step, mean_alpha, best, best_step, time.time() - start), flush=True)

    summary = dict(N=N, L=L, parity=parity, seed=seed, eta_g=eta, steps=steps,
                   training_evaluations=n_train, validation_evaluations=n_val,
                   training_supports=len(train_set), training_supports_sampled=len(memory),
                   validation_supports=len(val_set), best_step=best_step, best_validation_alpha=best,
                   sha256_best=hashlib.sha256((out / "best.npz").read_bytes()).hexdigest())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train one gate-sequence generator.")
    ap.add_argument("N", type=int, choices=sorted(LAYERS))
    ap.add_argument("parity", choices=("odd", "even"), help="parity of the support sizes used in the training")
    ap.add_argument("seed", type=int)
    ap.add_argument("--steps", type=int, help="number of training steps, a multiple of %d (default: 15000 for N=9, 150000 for N=15)" % N_VAL)
    ap.add_argument("--eta", type=float, default=ETA_G, help="weight of the SWAP penalty")
    ap.add_argument("--out", type=Path, help="output folder (default: runs/N{N}_L{L}/{parity}_{seed})")
    a = ap.parse_args()
    if a.steps and a.steps % N_VAL:
        ap.error("--steps must be a multiple of %d" % N_VAL)
    folder = a.out or Path(__file__).resolve().parent / "runs" / ("N%d_L%d" % (a.N, LAYERS[a.N])) / ("%s_%d" % (a.parity, a.seed))
    train(a.N, a.parity, a.seed, folder, a.steps, a.eta)
