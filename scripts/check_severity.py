from ghostwater.data.loader import load_leaks, load_year
from ghostwater.evaluation.loss import compare, true_night_flow
from ghostwater.models.detector import detect
from ghostwater.triage.severity import extra_night_flow
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("check_severity")


def main():
    cfg = load_config()
    det = cfg["detector"]
    start, end, win = det["night_start"], det["night_end"], det["baseline_days"]
    raw = get_path(cfg, "data_raw")
    data = load_year(raw, 2018)  # 2018 only. 2019 stays unseen.
    leaks = load_leaks(raw, 2018)  # ground truth, read here only for this check

    alarm = detect(
        data["pressures"],
        need=det["sensors_needed"],
        h=det["cusum_h"],
        start=start,
        end=end,
        win=win,
    )
    days = alarm.index[alarm.values]
    est = extra_night_flow(data["flows"], win, start, end)
    true = true_night_flow(leaks, start, end)
    df, s = compare(est, true, days)

    df.index = df.index.date
    df.index.name = "day"
    log.info("estimated vs true night leak flow (m3/h) on alarm days:\n%s", df.round(2).to_string())
    log.info("alarm days: %d, with an estimate: %d", s["days"], s["scored"])
    log.info("median estimated/true: %.2f (over %d days with true > 0)", s["median_ratio"], s["ratio_days"])
    log.info("correlation: %.3f", s["corr"])
    log.info("days estimate exceeds true: %d of %d", s["over"], s["scored"])


if __name__ == "__main__":
    main()
