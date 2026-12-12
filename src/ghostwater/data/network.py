def read_sections(path, names):
    """Pull the named [SECTION] blocks out of an EPANET .inp file."""
    out = {n: [] for n in names}
    cur = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.split(";")[0].strip()  # drop comments
            if not line:
                continue
            if line.startswith("["):
                cur = line.strip("[] ").upper()
                continue
            if cur in out:
                out[cur].append(line.split())
    return out


def node_xy(path):
    """Node id -> (x, y)."""
    rows = read_sections(path, ["COORDINATES"])["COORDINATES"]
    return {r[0]: (float(r[1]), float(r[2])) for r in rows}


def pipe_xy(path):
    """Pipe id -> midpoint of its two end nodes."""
    secs = read_sections(path, ["PIPES", "COORDINATES"])
    xy = {r[0]: (float(r[1]), float(r[2])) for r in secs["COORDINATES"]}
    out = {}
    for r in secs["PIPES"]:
        pid, a, b = r[0], r[1], r[2]
        if a in xy and b in xy:
            out[pid] = ((xy[a][0] + xy[b][0]) / 2, (xy[a][1] + xy[b][1]) / 2)
    return out


def dist(a, b):
    """Straight-line distance between two (x, y) points, in metres."""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
