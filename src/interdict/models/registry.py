"""Model bundle: everything needed to score and decide, stored without pickles.

The bundle is a directory with the LightGBM models in their text format, the isotonic calibration
map and the fitted policy as JSON, and a metadata file. Loading it never executes stored code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ..policy.costs import PolicyConfig
from ..policy.decide import PolicyState


@dataclass
class ModelBundle:
    directory: Path
    version: str
    features: list[str]
    booster: lgb.Booster
    typology_booster: lgb.Booster
    iso_x: np.ndarray
    iso_y: np.ndarray
    policy: PolicyState
    metadata: dict

    @classmethod
    def load(cls, directory: str | Path) -> ModelBundle:
        path = Path(directory)
        meta = json.loads((path / "metadata.json").read_text())
        calibration = json.loads((path / "calibration.json").read_text())
        policy = meta["policy"]
        return cls(
            directory=path,
            version=meta["version"],
            features=meta["features"],
            booster=lgb.Booster(model_file=str(path / "model.txt")),
            typology_booster=lgb.Booster(model_file=str(path / "typology.txt")),
            iso_x=np.asarray(calibration["x"], dtype=float),
            iso_y=np.asarray(calibration["y"], dtype=float),
            policy=PolicyState(
                PolicyConfig(**policy["config"]), policy["hold_shadow_price"], policy["risk_floor"]
            ),
            metadata=meta,
        )

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(X)

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        return np.interp(raw, self.iso_x, self.iso_y)

    def typology_probs(self, X: np.ndarray) -> np.ndarray:
        return self.typology_booster.predict(X)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(X, pred_contrib=True)
