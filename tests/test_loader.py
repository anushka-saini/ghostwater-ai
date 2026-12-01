from ghostwater.data.loader import read_scada_file, validate_frame


def write_csv(tmp_path, text):
    p = tmp_path / "x.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_reads_semicolon_and_decimal_comma(tmp_path):
    p = write_csv(
        tmp_path,
        "Timestamp;a;b\n"
        "2019-01-01 00:00:00;1,5;2,0\n"
        "2019-01-01 00:05:00;1,6;2,1\n",
    )
    df = read_scada_file(p)
    assert list(df.columns) == ["a", "b"]
    assert df.loc["2019-01-01 00:00:00", "a"] == 1.5


def test_validate_clean_data(tmp_path):
    p = write_csv(
        tmp_path,
        "Timestamp;a\n"
        "2019-01-01 00:00:00;1,0\n"
        "2019-01-01 00:05:00;1,1\n"
        "2019-01-01 00:10:00;1,2\n",
    )
    rep = validate_frame(read_scada_file(p))
    assert rep["missing_steps"] == 0
    assert rep["dup_timestamps"] == 0
    assert rep["nan_cells"] == 0


def test_validate_finds_gap_and_nan(tmp_path):
    p = write_csv(
        tmp_path,
        "Timestamp;a\n"
        "2019-01-01 00:00:00;1,0\n"
        "2019-01-01 00:05:00;\n"
        "2019-01-01 00:15:00;1,2\n",
    )
    rep = validate_frame(read_scada_file(p))
    assert rep["missing_steps"] == 1
    assert rep["nan_cells"] == 1