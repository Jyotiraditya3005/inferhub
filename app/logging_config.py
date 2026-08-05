"""
Structured (JSON) logging setup.

Every log line is a single JSON object with a stable schema, so it can be
piped straight into a log aggregator (Loki, CloudWatch, ELK) and filtered/
queried by field instead of grepped as free text.
"""
import json
import logging
import sys
import time


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in ("user_id", "deployment_id", "model_version", "latency_ms", "status", "gpu_id", "path"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level=logging.INFO):
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger("inferhub")
    root.handlers = [handler]
    root.setLevel(level)
    root.propagate = False
    return root


logger = configure_logging()


def log_event(message: str, level: int = logging.INFO, **fields):
    logger.log(level, message, extra=fields)
