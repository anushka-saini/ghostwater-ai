import numpy as np
import pandas as pd

from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.budget import matched_alarms, pick_h
from ghostwater.evaluation.events import episode_starts, placebo_rate, score_events
from ghostwater.models.baselines import cusum_count
from ghostwater.models.detector import sensor_z
from ghostwater.models.physical import sensor_drop
from ghostwater.utils.config import ROOT, get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("compare_detectors")
MIN_FLOW = 1.0  # a leak counts once it reaches this size (m3/h)
WIN = 7  # days allowed between leak start and alarm
BIG = 20.0  # eventual peak (m3/h) separating large from small leaks
BUDGETS = [30, 15]  # alarm episodes a year
HS_Z = [x / 2 for x in range(2, 81)]  # z-score thresholds: 1.0 to 40.0
HS_M = [float(h) for h in np.geomspace(0.001, 10, 41)]  # metre-days: 0.001 to 10
RATIO = 32  # h / k, as in the z-score detector (h=16, k=0.5)


def drop_days(drop, h, need):
    """Alarm episode days of the metre detector at threshold h, k = h / RATIO."""
    return episode_starts(cusum_count(drop, k=h / RATIO, h=h) >= need)


def score(days, starts, info, vf, last):
    """Caught counts, large/small split and chance for one set of alarm days."""
    ev, _ = score_events(days, starts, info["end"], vf, max_delay=WIN)
    big = ev["pipe"].map(info["peak"]) >= BIG
    chance, p95 = placebo_rate(days, starts, vf, last, max_delay=WIN)
    caught = int(ev["detected"].sum())
    return {
        "alarms": len(days),
        "caught": caught,
        "scored": len(ev),
        "large": f"{int(ev.loc[big, 'detected'].sum())}/{int(big.sum())}",
        "small": f"{int(ev.loc[~big, 'detected'].sum())}/{int((~big).sum())}",
        "chance": round(chance, 3),
        "p95": round(p95, 3),
        "beats": caught / len(ev) > p95,
    }


def main():
    cfg = load_config()
    d = cfg["detector"]
    raw = get_path(cfg, "data_raw")
    need = d["sensors_needed"]
    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 is not read here.
    starts = effective_start(leaks, MIN_FLOW)
    info = leak_events(leaks).set_index("pipe")
    pres = load_year(raw, 2018)["pressures"]
    args = (d["night_start"], d["night_end"], d["baseline_days"])
    z = sensor_z(pres, *args)
    drop = sensor_drop(pres, *args)
    vf, last = z.first_valid_index(), z.index[-1]

    vals = drop.stack().dropna()
    log.info("2018 drop series: median |value| %.4f m over %d sensor-days",
             vals.abs().median(), len(vals))

    sweep = []
    for h in HS_M:
        days = drop_days(drop, h, need)
        ev, _ = score_events(days, starts, info["end"], vf, max_delay=WIN)
        sweep.append({"h_m": h, "k_m": h / RATIO, "alarms": len(days),
                      "caught": int(ev["detected"].sum()), "scored": len(ev)})
    sweep = pd.DataFrame(sweep)
    log.info("metre detector sweep:\n%s", sweep.to_string(index=False))

    counts = dict(zip(sweep["h_m"], sweep["alarms"]))
    rows = []
    for target in BUDGETS:
        h, days = matched_alarms(z, target, HS_Z, d["cusum_h"], need)
        rows.append({"budget": target, "detector": "z-score", "h": h,
                     **score(days, starts, info, vf, last)})
        h = pick_h(counts, target, h0=0.0)  # ties go to the smaller h
        rows.append({"budget": target, "detector": "metres", "h": h,
                     **score(drop_days(drop, h, need), starts, info, vf, last)})
    comp = pd.DataFrame(rows)
    out = ROOT / "reports" / "detector_comparison.csv"
    out.parent.mkdir(exist_ok=True)
    comp.to_csv(out, index=False)
    log.info("head to head at matched alarm budgets:\n%s", comp.to_string(index=False))


if __name__ == "__main__":
    main()
