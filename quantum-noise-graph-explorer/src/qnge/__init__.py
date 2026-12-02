"""Quantum Noise Graph Explorer.

An independent computational research project by Ajmal (ajmal.science).
Classical, phenomenological simulation of correlated noise on qubit
layouts, analysed with correlation networks. No quantum dynamics are
simulated and no claim about real hardware follows from these models.
"""

from qnge.config import (
    AnomalySpec,
    CommonModeSpec,
    LocalSpec,
    ObservationSpec,
    Scenario,
    SpatialSpec,
    TemporalSpec,
    Topology,
)
from qnge.simulation.generate import Dataset, GroundTruth, generate

__all__ = [
    "AnomalySpec",
    "CommonModeSpec",
    "Dataset",
    "GroundTruth",
    "LocalSpec",
    "ObservationSpec",
    "Scenario",
    "SpatialSpec",
    "TemporalSpec",
    "Topology",
    "generate",
]

__version__ = "0.1.0"
