import json
import logging


def get_logger() -> logging.Logger:
    log = logging.getLogger("leafwitness")
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def event(name: str, **fields) -> None:
    get_logger().info(json.dumps({"event": name, **fields}, default=str))
