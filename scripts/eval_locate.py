import numpy as np
import pandas as pd

from ghostwater.data.labels import effective_start, leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.data.network import dist, node_xy, pipe_xy
from ghostwater.localization.locate import predict_xy, top_sensors
from ghostwater.models.detector import sensor_z
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("eval_locate")
MIN_FLOW = 1.0  # a leak "counts" once it reaches this size (m3/h)
LAG = 7  # days after the leak reaches MIN_FLOW
N_RANDOM = 50  # random-sensor draws per leak
SEED = 0


def main():
    cfg = load_config()
    det = cfg["detector"]
    raw = get_path(cfg, "data_raw")
    inp = raw / "L-TOWN.inp"
    nodes, pipes = node_xy(inp), pipe_xy(inp)

    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 stays unseen.
    starts = effective_start(leaks, MIN_FLOW)
    ends = leak_events(leaks).set_index("pipe")["end"]
    pres = load_year(raw, 2018)["pressures"]
    z = sensor_z(pres, det["night_start"], det["night_end"], det["baseline_days"])
    xy = {s: nodes[s] for s in pres.columns}
    names = list(xy)
    rng = np.random.default_rng(SEED)

    rows = []
    for pipe, s in starts.items():
        day = s.normalize() + pd.Timedelta(days=LAG)
        if day not in z.index or z.loc[day].isna().all():
            log.info("%s: skipped, no z on %s", pipe, day.date())
            continue
        z_day = z.loc[day]
        guess = predict_xy(z_day, xy)
        if guess is None:
            log.info("%s: skipped, no negative sensor on %s", pipe, day.date())
            continue
        true = pipes[pipe]
        worst = top_sensors(z_day, 1)[0]
        pick = rng.choice(names, size=N_RANDOM, replace=True)
        rows.append(
            {
                "pipe": pipe,
                "day": day.date(),
                "live": bool(ends[pipe] >= day),
                "centroid_m": dist(guess, true),
                "worst_m": dist(xy[worst], true),
                "random_m": float(np.mean([dist(xy[n], true) for n in pick])),
            }
        )

    df = pd.DataFrame(rows)
    log.info("\n%s", df.round(0).to_string(index=False))
    log.info("leaks located: %d of %d", len(df), len(starts))
    log.info("leaks still live on the scored day: %d of %d", df["live"].sum(), len(df))
    log.info("median centroid error: %.0f m", df["centroid_m"].median())
    log.info("median worst-sensor error: %.0f m", df["worst_m"].median())
    log.info("median random-sensor error: %.0f m", df["random_m"].median())
    beat = int((df["centroid_m"] < df["random_m"]).sum())
    log.info("centroid beat random: %d of %d leaks", beat, len(df))


if __name__ == "__main__":
    main()
