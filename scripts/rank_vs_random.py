import numpy as np
import pandas as pd

from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.budget import matched_alarms
from ghostwater.evaluation.events import placebo_rate, score_events
from ghostwater.features.ranking import rank_sensors
from ghostwater.models.detector import sensor_z
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("rank_vs_random")
MIN_FLOW = 1.0  # a leak "counts" once it reaches this size (m3/h)
WIN = 7  # days allowed between leak start and alarm
HS = [x / 2 for x in range(2, 81)]  # CUSUM thresholds searched: 1.0 to 40.0
BUDGETS = (30, 15)  # alarm episodes per year, as in the sparsity sweep
KS = (25, 16, 8)  # sensors kept
WARNING = (
    "OPTIMISTIC BY CONSTRUCTION: the ranking is built from 2018 leak labels and "
    "scored on the same 2018 leaks. Only held-out 2019 can test it; that is not run here."
)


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
    rank = rank_sensors(z_full, starts, days=WIN)
    log.warning(WARNING)
    log.info("sensor ranking, best first:\n%s", rank.round(2).to_string())

    def run(cols, target):
        h, days = matched_alarms(z_of(list(cols)), target, HS, h0, need)
        ev, _ = score_events(days, starts, ends, valid_from, max_delay=WIN)
        rate, _ = placebo_rate(days, starts, valid_from, last_day, max_delay=WIN)
        return h, len(days), int(ev["detected"].sum()), rate * len(ev), len(ev)

    rows = []
    for target in BUDGETS:
        for k in KS:
            h, n, caught, chance, scored = run(rank.index[:k], target)
            rand = [
                run(np.random.default_rng(seed).choice(pres.columns, k, replace=False), target)
                for seed in cfg["sparsity"]["drop_seeds"]
            ]
            rc = [r[2] for r in rand]
            rows.append(
                {
                    "budget": target,
                    "k": k,
                    "scored": scored,
                    "top_h": h,
                    "top_alarms": n,
                    "top_caught": caught,
                    "top_chance": chance,
                    "rand_alarms": np.mean([r[1] for r in rand]),
                    "rand_caught": np.mean(rc),
                    "rand_min": min(rc),
                    "rand_max": max(rc),
                    "rand_chance": np.mean([r[3] for r in rand]),
                }
            )

    df = pd.DataFrame(rows)
    log.info("top-k ranked vs k random (mean of %d seeds), matched alarm budgets:\n%s",
             len(cfg["sparsity"]["drop_seeds"]), df.round(2).to_string(index=False))
    log.warning(WARNING)


if __name__ == "__main__":
    main()
