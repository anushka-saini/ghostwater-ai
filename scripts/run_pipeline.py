import pandas as pd

from ghostwater.data.loader import load_year
from ghostwater.data.network import node_xy
from ghostwater.evaluation.events import episode_starts
from ghostwater.localization.locate import predict_xy, top_sensors
from ghostwater.models.baselines import cusum_count
from ghostwater.models.detector import detect, sensor_z
from ghostwater.triage.priority import action, confidence, priority
from ghostwater.triage.severity import extra_night_flow, litres_per_day
from ghostwater.utils.config import ROOT, get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("run_pipeline")
PLACEHOLDER_REPAIR_COST = 1.0  # PLACEHOLDER: same for every alert, so priority = loss * conf


def main():
    cfg = load_config()
    det = cfg["detector"]
    raw = get_path(cfg, "data_raw")
    data = load_year(raw, 2018)  # 2018 only. 2019 stays unseen.
    pres, flows = data["pressures"], data["flows"]
    nodes = node_xy(raw / "L-TOWN.inp")
    xy = {s: nodes[s] for s in pres.columns}

    z = sensor_z(pres, det["night_start"], det["night_end"], det["baseline_days"])
    alarm = detect(
        pres,
        need=det["sensors_needed"],
        h=det["cusum_h"],
        start=det["night_start"],
        end=det["night_end"],
        win=det["baseline_days"],
    )
    agree = cusum_count(z, h=det["cusum_h"])
    extra = extra_night_flow(flows, det["baseline_days"], det["night_start"], det["night_end"])

    rows = []
    for day in episode_starts(alarm):
        guess = predict_xy(z.loc[day], xy)
        loss = litres_per_day(max(extra.loc[day], 0.0)) if pd.notna(extra.loc[day]) else 0.0
        conf = confidence(int(agree.loc[day]))
        rows.append(
            {
                "day": day.date(),
                "n_sensors": int(agree.loc[day]),
                "top3": " ".join(top_sensors(z.loc[day], 3)),
                "x": guess[0] if guess else None,
                "y": guess[1] if guess else None,
                "loss_lpd": loss,
                "confidence": conf,
                "priority": priority(loss, conf, PLACEHOLDER_REPAIR_COST),
                "action": action(loss, conf),
            }
        )

    df = pd.DataFrame(rows).sort_values("priority", ascending=False)
    out = ROOT / "reports" / "alerts_2018.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    log.info("alerts: %d", len(df))
    log.info("top 10 by priority:\n%s", df.head(10).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
