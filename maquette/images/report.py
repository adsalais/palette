"""One append-only measurement per attempted trial, including failures."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time


@contextmanager
def trial(report: Path | None, **settings):
    if report is None:
        yield {}
        return

    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("a", encoding="utf-8") as stream:
        row = dict(settings, started_utc=datetime.now(timezone.utc).isoformat())
        start = time.perf_counter()
        try:
            yield row
        except (Exception, KeyboardInterrupt) as exc:
            row.update(status="error", error=str(exc) or type(exc).__name__)
            raise
        else:
            row.setdefault("status", "ok")
        finally:
            row["elapsed_s"] = round(time.perf_counter() - start, 3)
            stream.write(json.dumps(row, default=str, allow_nan=False) + "\n")
