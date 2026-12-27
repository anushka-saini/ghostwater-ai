import numpy as np
import pandas as pd

from ghostwater.data.leakdb import leak_fraction, load_scenario
from ghostwater.evaluation.protocols import adjust, event_level, pointwise
from ghostwater.utils.config import ROOT, get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("protocol_baselines")

N = 50
KS = [0.001, 0.01, 0.05]
SEEDS = [0, 1, 2, 3, 4]


def load_all(cache):
    """Label series and events for scenarios 1..N, from the cache only."""
    out = []
    for s_id in range(1, N + 1):
        path = cache / f"scenario_{s_id}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/explore_leakdb.py first")
        y, ev, _ = load_scenario(path)
        out.append((y, ev))
    return out


def score(preds, trues):
    """All three protocols for one detector. Timesteps are pooled over scenarios,
    point adjustment and events are taken per scenario so no event spans two."""
    pw = pointwise(np.concatenate(preds), np.concatenate(trues))
    adj = [adjust(p, t) for p, t in zip(preds, trues)]
    pa = pointwise(np.concatenate(adj), np.concatenate(trues))
    ev = [event_level(p, t) for p, t in zip(preds, trues)]
    row = {f"pw_{k}": v for k, v in pw.items()}
    row |= {f"pa_{k}": v for k, v in pa.items()}
    row |= {f"ev_{k}": sum(e[k] for e in ev) for k in ev[0]}
    return row


def random_k(trues, k):
    """Mean scores of 'leak on a random k fraction of timesteps' over SEEDS."""
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        preds = [(rng.random(len(t)) < k).astype(int) for t in trues]
        rows.append(score(preds, trues))
    return pd.DataFrame(rows).mean().to_dict()


def main():
    cfg = load_config()
    cache = get_path(cfg, "data_interim") / "leakdb_cache" / "net1"
    data = load_all(cache)
    trues = [y for y, _ in data]
    steps = np.concatenate([ev["steps"].to_numpy() for _, ev in data])
    log.info("scenarios: %d, timesteps: %d", len(trues), sum(len(t) for t in trues))
    log.info("leaky-timestep fraction overall: %.6f", leak_fraction(np.concatenate(trues)))
    log.info("true events: %d", len(steps))
    q = np.percentile(steps, [0, 25, 50, 75, 100])
    log.info(
        "event length in timesteps: min %g, q25 %g, median %g, q75 %g, max %g",
        *q,
    )
    rows = [
        {"detector": "always_negative"} | score([np.zeros_like(t) for t in trues], trues),
        {"detector": "always_positive"} | score([np.ones_like(t) for t in trues], trues),
    ]
    for k in KS:
        rows.append({"detector": f"random_k={k}"} | random_k(trues, k))
    tab = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        log.info("\n%s", tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    out = ROOT / "reports" / "protocol_baselines.csv"
    tab.to_csv(out, index=False)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
