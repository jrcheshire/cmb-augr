"""Download the PySM templates the slow tests read, retrying failed transfers.

CI runs this once and shares the astropy cache with every slow-test job, so the test
jobs do not each download from the template server. Usable locally to warm the cache::

    pixi run python scripts/fetch_pysm_templates.py
"""

from __future__ import annotations

import time
from urllib.error import URLError

import pysm3

# Covers d1, d10, d11, s1, s5, s6, a2, co3.
FG_MODELS = ("d1s1", "d10s5", "d11s6", "d1s1a2co3")
NSIDE = 16
ATTEMPTS = 5
WAIT_S = 30.0


def fetch(fg_model: str) -> None:
    """Build the sky, which reads (and so caches) its templates; retry on network errors."""
    from augr.compsep_sims import _seeded_component_config

    for attempt in range(1, ATTEMPTS + 1):
        try:
            pysm3.Sky(nside=NSIDE, component_config=_seeded_component_config(fg_model, 0))
            print(f"{fg_model}: ok", flush=True)
            return
        except (URLError, TimeoutError, ConnectionError) as err:
            print(f"{fg_model}: attempt {attempt}/{ATTEMPTS} failed: {err}", flush=True)
            if attempt == ATTEMPTS:
                raise
            time.sleep(WAIT_S * attempt)


if __name__ == "__main__":
    for model in FG_MODELS:
        fetch(model)
