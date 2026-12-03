from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.events import episode_starts, placebo_rate, score_events
from ghostwater.features.night import night_summary
from ghostwater.models.baselines import cusum_down, robust_z
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("run_baseline")
MIN_FLOW = 1.0  # a leak "counts" once it reaches this size (m3/h)


def report(name, alarm, starts, ends, valid_from, last_day):
    days = episode_starts(alarm)
    ev, unmatched = score_events(days, starts, ends, valid_from)
    hit = ev[ev["detected"]]
    mean, p95 = placebo_rate(days, starts, valid_from, last_day)
    log.info("== %s ==", name)
    log.info("alarm episodes in total: %d", len(days))
    log.info("leaks scored: %d (skipped, no baseline yet: %d)", len(ev), len(starts) - len(ev))
    log.info("detected: %d of %d", len(hit), len(ev))
    if len(hit):
        log.info("median delay (days): %.1f", hit["delay_days"].median())
    log.info("alarm episodes near no new leak: %d", unmatched)
    log.info("chance level with random leak dates: mean %.0f%%, 95th pct %.0f%%", 100 * mean, 100 * p95)
    log.info("\n%s", ev.to_string(index=False))


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 stays unseen.
    starts = effective_start(leaks, MIN_FLOW)
    ends = leak_events(leaks).set_index("pipe")["end"]
    data = load_year(raw, 2018)
    x = night_summary(data["pressures"]).mean(axis=1)
    z = robust_z(x)
    valid_from, last_day = z.first_valid_index(), z.index[-1]
    report("threshold z < -3", z < -3, starts, ends, valid_from, last_day)
    report("cusum k=0.5 h=5", cusum_down(z), starts, ends, valid_from, last_day)


if __name__ == "__main__":
    main()