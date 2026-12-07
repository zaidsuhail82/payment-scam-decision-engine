"""Per-payment model outputs for the calibration and test windows.

The policy what-if endpoint refits and replays the decision policy on these arrays. Training writes
them twice: as Parquet for analysis, and as a NumPy archive that the service reads, so the serving
install does not need pyarrow.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..sim.typologies import TYPOLOGY_NAMES

FIELDS = ("day", "amount", "vulnerable", "is_scam", "typology_index", "p", "rules")
WINDOWS = ("calibration", "test")
ARCHIVE = "policy_inputs.npz"

Arrays = dict[str, np.ndarray]


def arrays_from_frame(frame) -> Arrays:
    out = {name: frame[name].to_numpy() for name in FIELDS}
    out["pi"] = frame[[f"pi_{t}" for t in TYPOLOGY_NAMES]].to_numpy()
    return out


def save(report_dir: Path, frames: dict) -> Path:
    """Write the archive from the calibration and test prediction frames."""
    payload = {}
    for window in WINDOWS:
        for name, values in arrays_from_frame(frames[window]).items():
            payload[f"{window}_{name}"] = values
    path = Path(report_dir) / ARCHIVE
    np.savez_compressed(path, **payload)
    return path


def load(report_dir: Path) -> tuple[Arrays, Arrays]:
    """Return the calibration and test arrays, from the archive if present, otherwise from Parquet."""
    report_dir = Path(report_dir)
    archive = report_dir / ARCHIVE
    if archive.exists():
        with np.load(archive) as data:
            return tuple(  # type: ignore[return-value]
                {name: data[f"{window}_{name}"] for name in (*FIELDS, "pi")} for window in WINDOWS
            )
    import pandas as pd

    return tuple(  # type: ignore[return-value]
        arrays_from_frame(pd.read_parquet(report_dir / f"{window}_predictions.parquet")) for window in WINDOWS
    )


def from_parquet(report_dir: Path) -> Path:
    """Build the archive from existing Parquet files (for artefacts trained before the archive existed)."""
    import pandas as pd

    report_dir = Path(report_dir)
    frames = {w: pd.read_parquet(report_dir / f"{w}_predictions.parquet") for w in WINDOWS}
    return save(report_dir, frames)
