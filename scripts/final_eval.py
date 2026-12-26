import numpy as np
import pandas as pd

from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.data.network import dist, node_xy, pipe_xy
from ghostwater.evaluation.events import (
    episode_starts,
    placebo_rate,
    score_events,
    summarize,
)
from ghostwater.localization.locate import predict_xy
from ghostwater.models.detector import detect, sensor_z
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("final_eval")
MIN_FLOW = 1.0  # a leak counts once it reaches this size (m3/h)
WIN = 7         # days allowed between leak start and alarm
BIG = 20.0      # eventual peak (m3/h) separating large from small leaks
AFTER = 7       # days after leak start at which position is predicted


def run_year(raw, year, d, nxy, pxy):
    leaks = load_leaks(raw, year)
    starts = effective_start(leaks, MIN_FLOW)
    info = leak_events(leaks).set_index("pipe")
    pres = load_year(raw, year)["pressures"]

    z = sensor_z(pres, d["night_start"], d["night_end"], d["baseline_days"])
    alarm = detect(pres, d["sensors_needed"], d["cusum_h"],
                   d["night_start"], d["night_end"], d["baseline_days"])
    days = episode_starts(alarm)
    vf, last = z.first_valid_index(), z.index[-1]

    ev, unmatched = score_events(days, starts, info["end"], vf, max_delay=WIN)
    ev["big"] = ev["pipe"].map(info["peak"]) >= BIG
    chance, p95 = placebo_rate(days, starts, vf, last, max_delay=WIN)
    s = summarize(ev, chance, p95)
    hit = ev[ev["detected"]]
    big, small = ev[ev["big"]], ev[~ev["big"]]

    rng = np.random.default_rng(0)
    sensors = [c for c in pres.columns if c in nxy]
    errs, rands = [], []
    for pipe, st in starts.items():
        if pipe not in pxy:
            continue
        day = (st + pd.Timedelta(days=AFTER)).normalize()
        if day not in z.index or z.loc[day].isna().all():
            continue
        pred = predict_xy(z.loc[day], nxy)
        if pred is None:
            continue
        true = pxy[pipe]
        errs.append(dist(pred, true))
        rands.append(float(np.mean([dist(nxy[c], true) for c in rng.choice(sensors, 50)])))

    log.info("===== %d =====", year)
    log.info("pipes that leak: %d, reached %.0f m3/h: %d, scored: %d",
             leaks.shape[1], MIN_FLOW, len(starts), len(ev))
    log.info("alarm episodes: %d", len(days))
    log.info("caught: %d of %d (large %d/%d, small %d/%d)",
             ev["detected"].sum(), len(ev),
             big["detected"].sum(), len(big),
             small["detected"].sum(), len(small))
    if len(hit):
        log.info("median delay: %.1f days", hit["delay_days"].median())
    log.info("chance %.0f%% (95th %.0f%%), observed %.0f%% -> %s",
             100 * s["chance"], 100 * s["p95"], 100 * s["rate"],
             "BEATS CHANCE" if s["beats"] else "within chance")
    log.info("alarms near no new leak: %d", unmatched)
    if errs:
        log.info("localization: median %.0f m vs random %.0f m, better on %d of %d",
                 float(np.median(errs)), float(np.median(rands)),
                 int(sum(e < r for e, r in zip(errs, rands))), len(errs))
    log.info("\n%s", ev.to_string(index=False))


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    d = cfg["detector"]
    inp = raw / "L-TOWN.inp"
    nxy, pxy = node_xy(inp), pipe_xy(inp)
    log.info("frozen config: %s", d)
    for year in (2018, 2019):
        run_year(raw, year, d, nxy, pxy)


if __name__ == "__main__":
    main()