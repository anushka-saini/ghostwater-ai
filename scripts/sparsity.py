import numpy as np
import pandas as pd

from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.events import episode_starts, score_events
from ghostwater.models.detector import detect, sensor_z
from ghostwater.utils.config import ROOT, get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("sparsity")
MIN_FLOW = 1.0  # a leak "counts" once it reaches this size (m3/h)
WIN = 7  # days allowed between leak start and alarm


def main():
    cfg = load_config()
    det = cfg["detector"]
    raw = get_path(cfg, "data_raw")
    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 stays unseen.
    starts = effective_start(leaks, MIN_FLOW)
    ends = leak_events(leaks).set_index("pipe")["end"]
    pres = load_year(raw, 2018)["pressures"]
    z = sensor_z(pres, det["night_start"], det["night_end"], det["baseline_days"])
    valid_from = z.dropna(how="all").index[0]

    rows = []
    for frac in cfg["sparsity"]["drop_fractions"]:
        seeds = cfg["sparsity"]["drop_seeds"]
        for seed in seeds[:1] if frac == 0 else seeds:
            n_keep = round(pres.shape[1] * (1 - frac))
            keep = np.random.default_rng(seed).choice(pres.columns, n_keep, replace=False)
            alarm = detect(
                pres[list(keep)],
                need=det["sensors_needed"],
                h=det["cusum_h"],
                start=det["night_start"],
                end=det["night_end"],
                win=det["baseline_days"],
            )
            days = episode_starts(alarm)
            ev, _ = score_events(days, starts, ends, valid_from, max_delay=WIN)
            rows.append(
                {
                    "drop": frac,
                    "seed": seed,
                    "kept": n_keep,
                    "alarms": len(days),
                    "scored": len(ev),
                    "caught": int(ev["detected"].sum()),
                }
            )

    df = pd.DataFrame(rows)
    out = ROOT / "reports" / "sparsity.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    log.info("per run:\n%s", df.to_string(index=False))
    g = df.groupby("drop").agg(
        kept=("kept", "first"),
        runs=("seed", "count"),
        scored=("scored", "first"),
        mean_caught=("caught", "mean"),
        min_caught=("caught", "min"),
        max_caught=("caught", "max"),
        mean_alarms=("alarms", "mean"),
    )
    log.info("by fraction dropped:\n%s", g.round(2).to_string())


if __name__ == "__main__":
    main()
