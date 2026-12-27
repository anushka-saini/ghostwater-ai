import numpy as np
import pandas as pd
from water_benchmark_hub.leakdb import LeakDB

from ghostwater.data.leakdb import label_events, leak_fraction
from ghostwater.utils.config import ROOT, get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("explore_leakdb")

N = 50
STEP_MIN = 30  # LeakDB hydraulic step is 1800 s


def spread(x):
    """min / median / max of a list, as text."""
    if len(x) == 0:
        return "none"
    return f"min {np.min(x):g}, median {np.median(x):g}, max {np.max(x):g}"


def one(db, s_id, folder):
    """Load one Net1 scenario and describe its leak labels."""
    df = db.load_data([s_id], use_net1=True, download_dir=str(folder), verbose=False)[s_id]
    sensors = [c for c in df.columns if c not in ("labels", "timestamps")]
    y = df["labels"].to_numpy()
    ev = label_events(y, STEP_MIN)
    return {
        "scenario": s_id,
        "timesteps": len(df),
        "sensors": len(sensors),
        "events": len(ev),
        "leak_fraction": leak_fraction(y),
        "hours": ";".join(f"{h:g}" for h in ev["hours"]),
        "first_ts": df["timestamps"].iloc[0],
        "last_ts": df["timestamps"].iloc[-1],
    }


def main():
    cfg = load_config()
    folder = get_path(cfg, "data_interim") / "leakdb"
    db = LeakDB()
    rows = []
    for s_id in range(1, N + 1):
        r = one(db, s_id, folder)
        log.info(
            "scenario %d: %d steps, %d sensors, %d events, hours [%s]",
            s_id, r["timesteps"], r["sensors"], r["events"], r["hours"],
        )
        rows.append(r)
    tab = pd.DataFrame(rows)
    n_ev = tab["events"].to_numpy()
    hours = [float(h) for s in tab["hours"] for h in s.split(";") if h]
    log.info("scenarios used: %d", len(tab))
    log.info("timestamps: first %s, last %s", tab["first_ts"].iloc[0], tab["last_ts"].iloc[0])
    log.info("events per scenario: %s", spread(n_ev))
    log.info("scenarios with zero events: %d", int((n_ev == 0).sum()))
    log.info("event hours: %s", spread(hours))
    log.info("leak fraction per scenario: %s", spread(tab["leak_fraction"].to_numpy()))
    log.info("total events: %d", int(n_ev.sum()))
    out = ROOT / "reports" / "leakdb_summary.csv"
    tab.drop(columns=["first_ts", "last_ts"]).to_csv(out, index=False)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
