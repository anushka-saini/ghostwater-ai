from ghostwater.data.labels import leak_events, leak_flag
from ghostwater.data.loader import load_leaks
from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("label_summary")


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    leaks = load_leaks(raw, 2018)  # 2018 only. 2019 stays unseen until final test.
    flag = leak_flag(leaks)
    ev = leak_events(leaks)
    log.info("pipes in file: %d, pipes that ever leak: %d", leaks.shape[1], len(ev))
    log.info("share of time with any leak: %.1f%%", 100 * flag.mean())
    log.info("\n%s", ev.to_string(index=False))


if __name__ == "__main__":
    main()