from ghostwater.data.loader import load_year, validate_frame
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("validate_raw")


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    ends = {}
    for year in (2018, 2019):
        data = load_year(raw, year)
        for kind, df in data.items():
            log.info("%s %s: %s", year, kind, validate_frame(df))
        idx = data["pressures"].index
        ends[year] = (idx.min(), idx.max())
    log.info("2018 range: %s -> %s", *ends[2018])
    log.info("2019 range: %s -> %s", *ends[2019])
    log.info("2018 ends before 2019 starts: %s", ends[2018][1] < ends[2019][0])


if __name__ == "__main__":
    main()