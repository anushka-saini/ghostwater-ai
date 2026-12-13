import numpy as np
import pandas as pd

from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.budget import alarm_counts, pick_h
from ghostwater.evaluation.events import episode_starts, placebo_rate, score_events
from ghostwater.models.baselines import cusum_count
from ghostwater.models.detector import sensor_z
from ghostwater.utils.config import ROOT, get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("sparsity")
MIN_FLOW = 1.0  # a leak "counts" once it reaches this size (m3/h)
WIN = 7  # days allowed between leak start and alarm
HS = [x / 2 for x in range(2, 81)]  # CUSUM thresholds searched: 1.0 to 40.0


def main():
    cfg = load_config()
    det = cfg["detector"]
    need, h0 = det["sensors_needed"], det["cusum_h"]
    raw = get_path(cfg, "data_raw")
    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 stays unseen.
    starts = effective_start(leaks, MIN_FLOW)
    ends = leak_events(leaks).set_index("pipe")["end"]
    pres = load_year(raw, 2018)["pressures"]

    def z_of(cols):
        return sensor_z(pres[cols], det["night_start"], det["night_end"], det["baseline_days"])

    z_full = z_of(list(pres.columns))
    valid_from, last_day = z_full.dropna(how="all").index[0], z_full.index[-1]
    target = len(episode_starts(cusum_count(z_full, h=h0) >= need))
    log.info("full-sensor alarm budget: %d episodes at h=%.1f, need=%d", target, h0, need)

    rows = []
    for frac in cfg["sparsity"]["drop_fractions"]:
        seeds = cfg["sparsity"]["drop_seeds"]
        for seed in seeds[:1] if frac == 0 else seeds:
            n_keep = round(pres.shape[1] * (1 - frac))
            keep = np.random.default_rng(seed).choice(pres.columns, n_keep, replace=False)
            z = z_of(list(keep))
            h = pick_h(alarm_counts(z, HS, need), target, h0)
            days = episode_starts(cusum_count(z, h=h) >= need)
            ev, _ = score_events(days, starts, ends, valid_from, max_delay=WIN)
            rate, p95 = placebo_rate(days, starts, valid_from, last_day, max_delay=WIN)
            rows.append(
                {
                    "drop": frac,
                    "seed": seed,
                    "kept": n_keep,
                    "h": h,
                    "alarms": len(days),
                    "target": target,
                    "scored": len(ev),
                    "caught": int(ev["detected"].sum()),
                    "chance": rate * len(ev),
                    "chance_p95": p95 * len(ev),
                }
            )

    df = pd.DataFrame(rows)
    out = ROOT / "reports" / "sparsity.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    log.info(
        "per run (chance = leaks caught when the same alarms meet fake leaks on random days):\n%s",
        df.round(2).to_string(index=False),
    )
    g = df.groupby("drop").agg(
        kept=("kept", "first"),
        runs=("seed", "count"),
        scored=("scored", "first"),
        mean_h=("h", "mean"),
        min_h=("h", "min"),
        max_h=("h", "max"),
        mean_alarms=("alarms", "mean"),
        mean_caught=("caught", "mean"),
        min_caught=("caught", "min"),
        max_caught=("caught", "max"),
        mean_chance=("chance", "mean"),
    )
    log.info("by fraction dropped, at a matched alarm budget:\n%s", g.round(2).to_string())


if __name__ == "__main__":
    main()
