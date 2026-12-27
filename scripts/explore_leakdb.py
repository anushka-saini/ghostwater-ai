import time

import numpy as np
import pandas as pd

from ghostwater.data.leakdb import leak_fraction, load_scenario, save_scenario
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


def parse(s_id, raw):
    """Read one Net1 scenario from the original archive: labels and sensor count."""
    from water_benchmark_hub.leakdb import LeakDB  # slow import, cache misses only

    df = LeakDB().load_data([s_id], use_net1=True, download_dir=str(raw), verbose=False)[s_id]
    y = df["labels"].to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"scenario {s_id}: labels other than 0 and 1")
    sensors = len([c for c in df.columns if c not in ("labels", "timestamps")])
    return y.astype(int), sensors


def cached(s_id, raw, cache):
    """Labels, events and sensor count for one scenario, parsed once then cached."""
    path = cache / f"scenario_{s_id}.npz"
    if not path.exists():
        y, sensors = parse(s_id, raw)
        save_scenario(path, y, sensors, STEP_MIN)
    return load_scenario(path)


def main():
    t0 = time.perf_counter()
    cfg = load_config()
    raw = get_path(cfg, "data_interim") / "leakdb"
    cache = get_path(cfg, "data_interim") / "leakdb_cache" / "net1"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for s_id in range(1, N + 1):
        y, ev, sensors = cached(s_id, raw, cache)
        r = {
            "scenario": s_id,
            "timesteps": len(y),
            "sensors": sensors,
            "events": len(ev),
            "leak_fraction": leak_fraction(y),
            "hours": ";".join(f"{h:g}" for h in ev["hours"]),
        }
        log.info(
            "scenario %d: %d steps, %d sensors, %d events, hours [%s]",
            s_id, r["timesteps"], r["sensors"], r["events"], r["hours"],
        )
        rows.append(r)
    tab = pd.DataFrame(rows)
    n_ev = tab["events"].to_numpy()
    hours = [float(h) for s in tab["hours"] for h in s.split(";") if h]
    log.info("scenarios used: %d", len(tab))
    log.info("events per scenario: %s", spread(n_ev))
    log.info("scenarios with zero events: %d", int((n_ev == 0).sum()))
    log.info("event hours: %s", spread(hours))
    log.info("leak fraction per scenario: %s", spread(tab["leak_fraction"].to_numpy()))
    log.info("total events: %d", int(n_ev.sum()))
    out = ROOT / "reports" / "leakdb_summary.csv"
    tab.to_csv(out, index=False)
    log.info("wrote %s", out)
    log.info("runtime: %.2f s", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
