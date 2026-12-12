from ghostwater.data.loader import load_leaks, load_year
from ghostwater.data.network import node_xy, pipe_xy
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("check_network")


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    inp = raw / "L-TOWN.inp"
    nodes, pipes = node_xy(inp), pipe_xy(inp)
    log.info("nodes with coordinates: %d, pipes with midpoints: %d", len(nodes), len(pipes))

    sensors = list(load_year(raw, 2018)["pressures"].columns)
    leaks = list(load_leaks(raw, 2018).columns)
    log.info("sensors found in network: %d of %d", sum(s in nodes for s in sensors), len(sensors))
    log.info("leak pipes found in network: %d of %d", sum(p in pipes for p in leaks), len(leaks))
    log.info("missing sensors: %s", [s for s in sensors if s not in nodes])
    log.info("missing leak pipes: %s", [p for p in leaks if p not in pipes])

    xs = [p[0] for p in nodes.values()]
    ys = [p[1] for p in nodes.values()]
    log.info("network size: %.0f m wide, %.0f m tall", max(xs) - min(xs), max(ys) - min(ys))


if __name__ == "__main__":
    main()
