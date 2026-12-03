from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.events import episode_starts, placebo_rate, score_events
from ghostwater.features.night import night_summary
from ghostwater.models.baselines import any_cusum, cusum_down, robust_z
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("run_sensors")
MIN_FLOW = 1.0  # a leak "counts" once it reaches this size (m3/h)
BIG = 20.0  # eventual peak size (m3/h) that separates large from small leaks


def report(name, alarm, starts, ends, peaks, valid_from, last_day):
    days = episode_starts(alarm)
    for win in (7, 30):
        ev, unmatched = score_events(days, starts, ends, valid_from, max_delay=win)
        ev["big"] = ev["pipe"].map(peaks) >= BIG
        mean, p95 = placebo_rate(days, starts, valid_from, last_day, max_delay=win)
        big, small = ev[ev["big"]], ev[~ev["big"]]
        log.info(
            "%s | %2dd | alarms %2d | caught %d/%d (large %d/%d, small %d/%d) "
            "| no-new-leak alarms %d | chance %.0f%% (95th %.0f%%)",
            name, win, len(days), ev["detected"].sum(), len(ev),
            big["detected"].sum(), len(big), small["detected"].sum(), len(small),
            unmatched, 100 * mean, 100 * p95,
        )
        log.info("   caught: %s", list(ev.loc[ev["detected"], "pipe"]))


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 stays unseen.
    starts = effective_start(leaks, MIN_FLOW)
    info = leak_events(leaks).set_index("pipe")
    data = load_year(raw, 2018)
    pres = night_summary(data["pressures"])
    flow = night_summary(data["flows"])

    z_mean = robust_z(pres.mean(axis=1))
    z_pres = pres.apply(robust_z)
    z_flow = flow.apply(robust_z)
    valid_from, last_day = z_mean.first_valid_index(), z_mean.index[-1]

    runs = {
        "mean pressure      ": cusum_down(z_mean.clip(-10, 10)),
        "any pressure sensor": any_cusum(z_pres),
        "any pressure/flow  ": any_cusum(z_pres) | any_cusum(z_flow, sign=-1.0),
    }
    for name, alarm in runs.items():
        report(name, alarm, starts, info["end"], info["peak"], valid_from, last_day)


if __name__ == "__main__":
    main()