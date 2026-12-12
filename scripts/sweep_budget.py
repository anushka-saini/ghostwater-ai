from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.events import (
    episode_starts,
    placebo_rate,
    score_events,
    summarize,
)
from ghostwater.features.night import night_summary
from ghostwater.features.residual import loo_residual
from ghostwater.models.baselines import cusum_count, cusum_down, robust_z
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("sweep")
MIN_FLOW = 1.0
BIG = 20.0
WIN = 7  # days allowed between leak start and alarm
HS = [4, 6, 10, 16, 25]  # CUSUM threshold: higher = fewer alarms


def row(name, h, alarm, starts, ends, peaks, valid_from, last_day):
    days = episode_starts(alarm)
    ev, _ = score_events(days, starts, ends, valid_from, max_delay=WIN)
    ev["big"] = ev["pipe"].map(peaks) >= BIG
    chance, p95 = placebo_rate(days, starts, valid_from, last_day, max_delay=WIN, n=100)
    s = summarize(ev, chance, p95)
    big, small = ev[ev["big"]], ev[~ev["big"]]
    log.info(
        "%-12s h=%-3d alarms %2d | caught %2d/%d = %3.0f%% (L %d/%d, S %d/%d) "
        "| chance %3.0f%% (95th %3.0f%%) | %s",
        name, h, len(days), ev["detected"].sum(), len(ev), 100 * s["rate"],
        big["detected"].sum(), len(big), small["detected"].sum(), len(small),
        100 * s["chance"], 100 * s["p95"], "BEATS" if s["beats"] else "-",
    )


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 stays unseen.
    starts = effective_start(leaks, MIN_FLOW)
    info = leak_events(leaks).set_index("pipe")
    pres = night_summary(load_year(raw, 2018)["pressures"])

    z_mean = robust_z(pres.mean(axis=1)).clip(-10, 10)
    z_raw = pres.apply(robust_z)
    z_res = loo_residual(pres).apply(robust_z)
    vf, last = z_mean.first_valid_index(), z_mean.index[-1]
    args = (starts, info["end"], info["peak"], vf, last)

    for h in HS:
        row("mean", h, cusum_down(z_mean, h=h), *args)
    for need in (1, 2):
        for h in HS:
            row(f"raw {need}+", h, cusum_count(z_raw, h=h) >= need, *args)
            row(f"resid {need}+", h, cusum_count(z_res, h=h) >= need, *args)


if __name__ == "__main__":
    main()