import sys

import matplotlib.pyplot as plt
import pandas as pd

from ghostwater.data.labels import leak_events
from ghostwater.data.loader import load_leaks, load_year
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("plot_onset")


def main():
    plt.switch_backend("Agg")  # save to file, no window needed
    pipe = sys.argv[1] if len(sys.argv) > 1 else "p628"
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    out = get_path(cfg, "figures")
    out.mkdir(parents=True, exist_ok=True)

    leaks = load_leaks(raw, 2018)  # 2018 only
    start = leak_events(leaks).set_index("pipe").loc[pipe, "start"]
    data = load_year(raw, 2018)
    lo, hi = start - pd.Timedelta(days=7), start + pd.Timedelta(days=7)

    leak = leaks.loc[lo:hi, pipe].resample("1h").mean()
    pres = data["pressures"].loc[lo:hi].resample("1h").mean()
    flow = data["flows"].loc[lo:hi].resample("1h").mean()

    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(leak.index, leak.values)
    ax[0].set_ylabel("true leak flow (m3/h)")
    ax[1].plot(pres.index, pres.mean(axis=1))
    ax[1].set_ylabel("mean pressure (m)")
    for c in flow.columns:
        ax[2].plot(flow.index, flow[c], label=c)
    ax[2].set_ylabel("flow (m3/h)")
    ax[2].legend()
    for a in ax:
        a.axvline(start, color="red", linestyle="--")
    ax[0].set_title(f"Leak {pipe} starts at {start} (red line). Hourly averages.")
    fig.tight_layout()
    path = out / f"onset_{pipe}.png"
    fig.savefig(path, dpi=120)
    log.info("saved %s", path)


if __name__ == "__main__":
    main()