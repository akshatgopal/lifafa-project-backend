import logging
import signal
import sys

from app.clients.ollama_client import get_ollama
from app.clients.supabase_client import get_supabase
from app.config import get_settings
from app.worker.poller import ShutdownFlag, run_forever


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


def main() -> int:
    _configure_logging()
    log = logging.getLogger("lifafa-worker")

    try:
        settings = get_settings()
    except Exception as exc:
        log.error("Failed to load settings: %s", exc)
        return 2

    supabase = get_supabase()
    ollama = get_ollama()

    shutdown = ShutdownFlag()

    def _handle_signal(signum, _frame):
        log.info("Received signal %s, finishing current task...", signum)
        shutdown.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        run_forever(settings, supabase, ollama, shutdown)
    except KeyboardInterrupt:
        shutdown.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
