"""Stage-local execution logging for scientific workflows."""

from contextlib import contextmanager
from datetime import UTC, datetime
import logging
from time import perf_counter


@contextmanager
def stage_log(resolved, name):
    started = perf_counter()
    logger = logging.Logger(name)
    handler = logging.FileHandler(resolved.paths.logs / f"{name}.log", encoding="utf-8")
    logger.addHandler(handler)
    logger.info("Started %s\nStage %s\nInput %s", datetime.now(UTC).isoformat(),
                resolved.paths.directory, resolved.input_file)
    try:
        yield logger
    except BaseException:
        logger.exception("%s failed at %s", name, datetime.now(UTC).isoformat())
        raise
    else:
        logger.info("Completed %s", datetime.now(UTC).isoformat())
    finally:
        logger.info("Elapsed %.3f s", perf_counter() - started)
        handler.close()


def status(log, message):
    print(message, flush=True)
    log.info(message)
