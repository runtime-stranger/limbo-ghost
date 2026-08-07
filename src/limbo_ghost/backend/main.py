"""uvicorn entry point for the LIMBO-GHOST backend.

Run with::

    uvicorn limbo_ghost.backend.main:app --host 0.0.0.0 --port 8000

or directly::

    python -m limbo_ghost.backend.main
"""

from __future__ import annotations

import uvicorn

from limbo_ghost.backend import create_app
from limbo_ghost.utils.config import Settings

app = create_app()


def main() -> None:
    """Launch the uvicorn server with settings from the environment."""
    cfg: Settings = Settings.from_env()
    uvicorn.run(
        "limbo_ghost.backend.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=cfg.debug,
    )


if __name__ == "__main__":
    main()
