from ghostwater.data.labels import effective_start
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.events import episode_starts, score_events
from ghostwater.features.night import night_summary
from ghostwater.models.baselines import cusum_down, robust_z
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("run_baseline")
MIN_FLOW = 1.0  # a leak "counts" once it reaches this size (m3/h)


def report(name, alarm, starts, valid_from):
    days = episode_starts(alarm)
    ev, unmatched = score_events(days, starts, valid_from)
    skipped = len(starts) - len(ev)
    hit = ev[ev["detected"]]
    log.info("== %s ==", name)
    log.info("leaks scored: %d (skipped, no baseline yet: %d)", len(ev), skipped)
    log.info("detected: %d of %d", len(hit), len(ev))
    if len(hit):
        log.info("median delay (days): %.1f", hit["delay_days"].median())
    log.info("alarm episodes near no new leak: %d", unmatched)
    log.info("\n%s", ev.to_string(index=False))


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 stays unseen.
    starts = effective_start(leaks, MIN_FLOW)
    data = load_year(raw, 2018)
    x = night_summary(data["pressures"]).mean(axis=1)
    z = robust_z(x)
    valid_from = z.first_valid_index()
    report("threshold z < -3", z < -3, starts, valid_from)
    report("cusum k=0.5 h=5", cusum_down(z), starts, valid_from)


if __name__ == "__main__":
    main()