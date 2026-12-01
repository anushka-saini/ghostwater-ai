from ghostwater.utils.config import get_path, load_config
from ghostwater.utils.logging import get_logger

log = get_logger("inspect_raw")


def main():
    cfg = load_config()
    raw = get_path(cfg, "data_raw")
    files = sorted(p for p in raw.rglob("*") if p.is_file() and p.name != ".gitkeep")
    if not files:
        log.error("No files found in %s", raw)
        return
    for p in files:
        mb = p.stat().st_size / 1e6
        log.info("%s (%.2f MB)", p.relative_to(raw), mb)
        if p.suffix.lower() == ".csv":
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                for i in range(3):
                    line = f.readline().rstrip("\n")
                    log.info("  line %d: %s", i + 1, line[:120])


if __name__ == "__main__":
    main()