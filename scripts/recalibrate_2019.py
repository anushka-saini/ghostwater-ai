from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.events import (
    episode_starts,
    placebo_rate,
    score_events,
    summarize,
)
from ghostwater.models.detector import detect
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("recalibrate")
MIN_FLOW = 1.0
WIN = 7
TARGET = 30  # alarms a year a utility could chase


def alarms_at(pres, h, d):
    a = detect(pres, d["sensors_needed"], h, d["night_start"],
               d["night_end"], d["baseline_days"])
    return a, episode_starts(a)


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    d = cfg["detector"]
    pres = load_year(raw, 2019)["pressures"]

    # pick h using alarm counts only. no leak labels are read here.
    best = None
    for i in range(2, 80):
        h = i * 0.5
        _, days = alarms_at(pres, h, d)
        gap = abs(len(days) - TARGET)
        if best is None or gap < best[0]:
            best = (gap, h, len(days))
    _, h, n = best
    log.info("chose h=%.1f giving %d alarms, target %d (no labels used)", h, n, TARGET)

    leaks = load_leaks(raw, 2019)
    starts = effective_start(leaks, MIN_FLOW)
    info = leak_events(leaks).set_index("pipe")
    alarm, days = alarms_at(pres, h, d)
    vf, last = alarm.index[d["baseline_days"]], alarm.index[-1]
    ev, unmatched = score_events(days, starts, info["end"], vf, max_delay=WIN)
    chance, p95 = placebo_rate(days, starts, vf, last, max_delay=WIN)
    s = summarize(ev, chance, p95)
    log.info("caught %d of %d = %.0f%%, chance %.0f%% (95th %.0f%%) -> %s",
             ev["detected"].sum(), len(ev), 100 * s["rate"],
             100 * s["chance"], 100 * s["p95"],
             "BEATS CHANCE" if s["beats"] else "within chance")
    log.info("alarms near no new leak: %d", unmatched)
    log.info("\n%s", ev.to_string(index=False))


if __name__ == "__main__":
    main()