from ghostwater.data.network import dist, node_xy, pipe_xy

INP = """[JUNCTIONS]
;id  elev
n1   10
n2   12

[PIPES]
;id  from  to   len
p1   n1    n2   100   ; a comment

[COORDINATES]
n1   0     0
n2   10    0
"""


def write_inp(tmp_path):
    p = tmp_path / "net.inp"
    p.write_text(INP, encoding="utf-8")
    return p


def test_node_coordinates(tmp_path):
    xy = node_xy(write_inp(tmp_path))
    assert xy["n1"] == (0.0, 0.0)
    assert xy["n2"] == (10.0, 0.0)


def test_pipe_midpoint_ignores_comments(tmp_path):
    assert pipe_xy(write_inp(tmp_path))["p1"] == (5.0, 0.0)


def test_dist():
    assert dist((0, 0), (3, 4)) == 5.0
