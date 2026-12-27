from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.budget import alarm_counts, matched_alarms
from ghostwater.evaluation.events import placebo_rate, score_events, summarize
from ghostwater.models.detector import sensor_z
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("recalibrate")
MIN_FLOW = 1.0  # a leak counts once it reaches this size (m3/h)
WIN = 7  # days allowed between leak start and alarm
BIG = 20.0  # eventual peak (m3/h) separating large from small leaks
TARGET = 30  # alarm episodes a year a utility could chase
HS = [x / 2 for x in range(2, 81)]  # CUSUM thresholds searched: 1.0 to 40.0


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    d = cfg["detector"]
    need, h0 = d["sensors_needed"], d["cusum_h"]
    pres = load_year(raw, 2019)["pressures"]
    z = sensor_z(pres, d["night_start"], d["night_end"], d["baseline_days"])

    # h is chosen from 2019 alarm counts alone. No 2019 leak file has been
    # loaded at this point, and none is loaded until h is fixed.
    counts = alarm_counts(z, HS, need)
    h, days = matched_alarms(z, TARGET, HS, h0, need)
    log.info("frozen h=%.1f gives %d alarm episodes on 2019", h0, counts[h0])
    log.info("chose h=%.1f giving %d alarm episodes, target %d (no labels used)",
             h, len(days), TARGET)
    if h in (HS[0], HS[-1]):
        log.info("chosen h is at the edge of the searched range %.1f-%.1f", HS[0], HS[-1])

    # h is now fixed. Only from here on are the 2019 leak labels read.
    leaks = load_leaks(raw, 2019)
    starts = effective_start(leaks, MIN_FLOW)
    info = leak_events(leaks).set_index("pipe")
    vf, last = z.first_valid_index(), z.index[-1]
    ev, unmatched = score_events(days, starts, info["end"], vf, max_delay=WIN)
    ev["big"] = ev["pipe"].map(info["peak"]) >= BIG
    chance, p95 = placebo_rate(days, starts, vf, last, max_delay=WIN)
    s = summarize(ev, chance, p95)
    big, small = ev[ev["big"]], ev[~ev["big"]]
    log.info("caught %d of %d (large %d/%d, small %d/%d)",
             ev["detected"].sum(), len(ev),
             big["detected"].sum(), len(big),
             small["detected"].sum(), len(small))
    log.info("observed %.0f%%, chance %.0f%% (95th %.0f%%) -> %s",
             100 * s["rate"], 100 * s["chance"], 100 * s["p95"],
             "BEATS CHANCE" if s["beats"] else "within chance")
    log.info("alarms near no new leak: %d", unmatched)
    log.info("\n%s", ev.to_string(index=False))


if __name__ == "__main__":
    main()
