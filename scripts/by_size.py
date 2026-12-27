import pandas as pd

from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.events import episode_starts, placebo_rate, score_events
from ghostwater.models.baselines import cusum_count
from ghostwater.models.detector import sensor_z
from ghostwater.utils.config import ROOT, get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("by_size")
MIN_FLOW = 1.0  # a leak counts once it reaches this size (m3/h)
WIN = 7  # days allowed between leak start and alarm
BIG = 20.0  # eventual peak (m3/h) separating large from small leaks
# Fixed in advance, no tuning here: 2018 at the config h, 2019 at the h
# chosen from 2019 alarm counts alone in recalibrate_2019.py.
H = {2018: 16.0, 2019: 6.0}


def year_rows(raw, year, h, d):
    """One row per size stratum: leaks, caught, recall, chance on that stratum."""
    leaks = load_leaks(raw, year)
    starts = effective_start(leaks, MIN_FLOW)
    info = leak_events(leaks).set_index("pipe")
    pres = load_year(raw, year)["pressures"]
    z = sensor_z(pres, d["night_start"], d["night_end"], d["baseline_days"])
    days = episode_starts(cusum_count(z, h=h) >= d["sensors_needed"])
    vf, last = z.first_valid_index(), z.index[-1]

    ev, _ = score_events(days, starts, info["end"], vf, max_delay=WIN)
    ev["peak"] = ev["pipe"].map(info["peak"])
    rows = []
    for size, part in (("large", ev[ev["peak"] >= BIG]), ("small", ev[ev["peak"] < BIG])):
        chance, p95 = placebo_rate(days, starts[part["pipe"]], vf, last, max_delay=WIN)
        caught = int(part["detected"].sum())
        recall = caught / len(part) if len(part) else float("nan")
        rows.append(
            {
                "year": year,
                "h": h,
                "alarms": len(days),
                "size": size,
                "leaks": len(part),
                "median_peak": round(float(part["peak"].median()), 2),
                "caught": caught,
                "recall": round(recall, 3),
                "chance": round(chance, 3),
                "p95": round(p95, 3),
                "beats": recall > p95,
            }
        )
    return rows


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    d = cfg["detector"]
    rows = []
    for year, h in H.items():
        rows += year_rows(raw, year, h, d)
    df = pd.DataFrame(rows)
    out = ROOT / "reports" / "by_size.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    log.info("scored leaks by size (large = peak >= %.0f m3/h):\n%s", BIG, df.to_string(index=False))


if __name__ == "__main__":
    main()
