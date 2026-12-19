"""A reproducible NumPy continual-learning experiment, implemented for this course.

Experience replay is an established method, not an algorithmic novelty claim.
No code is copied from VisAi or the cited paper. See configs/protocol.json.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent


def load_data():
    train = np.loadtxt(ROOT / "data/optdigits.tra", delimiter=",", dtype=np.uint8)
    test = np.loadtxt(ROOT / "data/optdigits.tes", delimiter=",", dtype=np.uint8)
    assert train.shape == (3823, 65) and test.shape == (1797, 65)
    assert train[:, :64].max() <= 16 and test[:, :64].max() <= 16
    return train[:, :64], train[:, 64], test[:, :64], test[:, 64]


def split_train(y, seed=2026, fraction=0.2):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in range(10):
        ids = rng.permutation(np.flatnonzero(y == c))
        n = round(len(ids) * fraction)
        val.extend(ids[:n].tolist())
        train.extend(ids[n:].tolist())
    return np.array(sorted(train)), np.array(sorted(val))


class MLP:
    def __init__(self, seed=0, dims=(64, 64, 32, 10)):
        rng = np.random.default_rng(seed)
        self.params = []
        for a, b in zip(dims[:-1], dims[1:]):
            self.params.extend([(rng.standard_normal((a, b)) * np.sqrt(2/a)).astype(np.float64),
                                np.zeros(b)])
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        acts = [x]
        for i in range(0, len(self.params), 2):
            z = acts[-1] @ self.params[i] + self.params[i+1]
            acts.append(np.maximum(z, 0) if i < len(self.params)-2 else z)
        return acts

    def loss_grads(self, x, y):
        acts = self.forward(x)
        z = acts[-1] - acts[-1].max(axis=1, keepdims=True)
        exp = np.exp(z)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = float(np.mean(np.log(exp.sum(axis=1)) - z[np.arange(len(y)), y]))
        delta = probs.copy()
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        grads = [None] * len(self.params)
        for layer in range(len(self.params)//2-1, -1, -1):
            k = 2*layer
            grads[k] = acts[layer].T @ delta
            grads[k+1] = delta.sum(axis=0)
            if layer:
                delta = (delta @ self.params[k].T) * (acts[layer] > 0)
        return loss, grads

    def step(self, x, y, lr):
        loss, grads = self.loss_grads(x, y)
        self.t += 1
        for k, g in enumerate(grads):
            self.m[k] = 0.9*self.m[k] + 0.1*g
            self.v[k] = 0.999*self.v[k] + 0.001*g*g
            self.params[k] -= lr * (self.m[k]/(1-0.9**self.t)) / (np.sqrt(self.v[k]/(1-0.999**self.t)) + 1e-8)
        return loss

    def predict(self, x):
        return self.forward(x)[-1].argmax(axis=1)


class Memory:
    """IDs refer to training rows only. Payload: 64 uint8 pixels + uint8 label."""
    def __init__(self, policy, capacity, seed):
        self.policy, self.capacity = policy, capacity
        self.rng = np.random.default_rng(seed)
        self.ids = np.empty(0, dtype=np.int64)
        self.seen = 0

    def update(self, incoming, labels):
        if not self.capacity:
            return
        if self.policy == "fifo":
            self.ids = np.concatenate([self.ids, incoming])[-self.capacity:]
        elif self.policy == "reservoir":
            bank = self.ids.tolist()
            for item in incoming:
                self.seen += 1
                if len(bank) < self.capacity:
                    bank.append(int(item))
                else:
                    j = self.rng.integers(self.seen)
                    if j < self.capacity:
                        bank[j] = int(item)
            self.ids = np.array(bank, dtype=np.int64)
        elif self.policy == "balanced":
            candidates = np.concatenate([self.ids, incoming])
            classes = np.unique(labels[candidates])
            parts = []
            for j, c in enumerate(classes):
                quota = self.capacity//len(classes) + (j < self.capacity % len(classes))
                pool = candidates[labels[candidates] == c]
                parts.append(self.rng.choice(pool, min(quota, len(pool)), replace=False))
            self.ids = np.concatenate(parts)
        else:
            raise ValueError(self.policy)
        assert len(self.ids) <= self.capacity and len(np.unique(self.ids)) == len(self.ids)


def metrics(matrix):
    a = np.asarray(matrix)
    forgetting = np.mean([max(a[j, i] for j in range(i, len(a)-1))-a[-1, i]
                          for i in range(len(a)-1)])
    return {"final_accuracy": float(a[-1].mean()), "forgetting": float(forgetting),
            "old_accuracy": float(a[-1, :-1].mean()), "new_accuracy": float(a[-1, -1]),
            "seen_curve": [float(a[t, :t+1].mean()) for t in range(len(a))]}


def run_one(method, seed, order_name, cfg, output):
    raw, y, raw_test, yt = load_data()
    tr, va = split_train(y, cfg["split_seed"], cfg["validation_fraction"])
    x, xt = raw.astype(np.float64)/16.0, raw_test.astype(np.float64)/16.0
    order = cfg["orders"][order_name]
    tasks = [tr[(y[tr]//2) == k] for k in order]
    test_ids = [np.flatnonzero((yt//2) == k) for k in order]
    val_ids = [va[(y[va]//2) == k] for k in order]
    model = MLP(seed, (64, *cfg["hidden"], 10))
    policy, cap = method.split("_")[0], int(method.split("_")[-1]) if method.split("_")[-1].isdigit() else 0
    mem = Memory(policy, cap, 30000+seed)
    replay_rng = np.random.default_rng(20000+seed)
    joint_rng = np.random.default_rng(40000+seed)
    current_rng = np.random.default_rng(10000+seed)
    rows, val_rows, history, snapshots = [], [], [], []
    updates, examples = 0, 0
    start = time.perf_counter()
    for stage, ids in enumerate(tasks):
        for epoch in range(cfg["epochs_per_task"]):
            shuffled = current_rng.permutation(ids)
            losses = []
            for offset in range(0, len(ids), cfg["current_batch"]):
                current = shuffled[offset:offset+cfg["current_batch"]]
                if method == "joint":
                    chosen = joint_rng.choice(tr, 2*len(current), replace=True)
                elif len(mem.ids):
                    replay = replay_rng.choice(mem.ids, len(current), replace=True)
                    chosen = np.concatenate([current, replay])
                elif method == "finetune":
                    chosen = current
                else:
                    chosen = np.concatenate([current, current])
                losses.append(model.step(x[chosen], y[chosen], cfg["learning_rate"]))
                updates += 1
                examples += len(chosen)
            history.append({"stage": stage+1, "epoch": epoch+1, "loss": float(np.mean(losses))})
        p = model.predict(xt)
        pv = model.predict(x[va])
        rows.append([float(np.mean(p[ii] == yt[ii])) for ii in test_ids])
        val_rows.append([float(np.mean(model.predict(x[ii]) == y[ii])) for ii in val_ids])
        # Write only once per unique incoming sample, after all training at this stage.
        incoming = np.random.default_rng(50000+seed+stage).permutation(ids)
        mem.update(incoming, y)
        assert np.isin(mem.ids, np.concatenate(tasks[:stage+1])).all()
        assert not np.isin(mem.ids, va).any()
        snapshots.append({"stage": stage+1, "ids": mem.ids.tolist(),
                          "counts": np.bincount(y[mem.ids], minlength=10).tolist()})
    elapsed = time.perf_counter()-start
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (yt, p), 1)
    result = {"method": method, "seed": seed, "order": order_name, "task_pairs": [[2*k, 2*k+1] for k in order],
              "config": cfg, "test_matrix": rows, "validation_matrix": val_rows,
              "metrics": metrics(rows), "validation_metrics": metrics(val_rows),
              "final_micro_accuracy": float(np.mean(p == yt)),
              "history": history, "memory_snapshots": snapshots,
              "final_predictions": p.tolist(), "confusion": confusion.tolist(),
              "updates": updates, "processed_examples": examples,
              "seconds": elapsed, "memory_capacity": cap, "payload_bytes": cap*65,
              "model_parameters": sum(p.size for p in model.params),
              "model_parameter_bytes": sum(p.nbytes for p in model.params),
              "protocol_sha256": hashlib.sha256((ROOT/"configs/protocol.json").read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "runtime": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                          "processor": platform.processor(), "device": "CPU", "threads": os.environ["OPENBLAS_NUM_THREADS"]}}
    output.mkdir(parents=True, exist_ok=True)
    name = f"{order_name}_{method}_s{seed}"
    (output/f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(output/f"{name}.npz", **{f"p{i}": p for i,p in enumerate(model.params)})
    print(f"{name}: acc={result['metrics']['final_accuracy']:.4f} forgetting={result['metrics']['forgetting']:.4f} {elapsed:.1f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["main", "robustness", "all", "smoke"], default="all")
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT/"configs/protocol.json").read_text(encoding="utf-8"))
    jobs = []
    if args.suite in ("main", "all"):
        jobs.extend((m,s,"forward") for s in cfg["seeds"] for m in cfg["main_methods"])
    if args.suite in ("robustness", "all"):
        jobs.extend((m,s,o) for o in ("reverse", "permuted") for s in cfg["seeds"] for m in cfg["robustness_methods"])
    if args.suite == "smoke":
        cfg["epochs_per_task"] = 1
        jobs = [("reservoir_100",0,"forward")]
        if args.output == ROOT/"results":
            args.output = ROOT/"tmp/smoke"
    for m,s,o in jobs:
        dest = args.output/f"{o}_{m}_s{s}.json"
        if dest.exists() and not args.overwrite:
            old = json.loads(dest.read_text(encoding="utf-8"))
            expected = hashlib.sha256((ROOT/"configs/protocol.json").read_bytes()).hexdigest()
            source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            if old["protocol_sha256"] != expected or old["source_sha256"] != source or old["config"] != cfg:
                raise RuntimeError(f"Stale run: {dest}; use separate output or --overwrite")
            print(f"Verified existing run: {dest.name}", flush=True)
            continue
        run_one(m,s,o,cfg,args.output)


if __name__ == "__main__":
    main()
