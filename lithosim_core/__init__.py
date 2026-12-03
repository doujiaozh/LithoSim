"""LithoSim - a compact, dependency-light lithography simulation toolkit.

The package is named ``lithosim_core`` so that the command-line entry point can
be called ``lithosim.py`` without shadowing the package on ``sys.path``.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .optics import (
    AerialImage,
    MaskPattern,
    OpticalParameters,
    SourcePoint,
    coordinate_nm,
    contact_mask_from_half_widths,
    generate_source_points,
    line_mask_from_edges,
    make_pattern,
    simulate_aerial_image,
)
from .euv_mirror import (
    EUVResult,
    EUVStack,
    Layer,
    Material,
    MO,
    RU,
    SI,
    VACUUM,
)
from .resist_opc import (
    OPCIteration,
    OPCResult,
    ResistParameters,
    develop,
    measure_cd,
    run_opc,
    threshold_edges_1d,
)
from .control import (
    PIDGains,
    SCurveProfile,
    ServoResult,
    StageController,
    StageParameters,
    simulate_stage,
)

__all__ = [
    "__version__",
    "AerialImage",
    "MaskPattern",
    "OpticalParameters",
    "SourcePoint",
    "coordinate_nm",
    "contact_mask_from_half_widths",
    "generate_source_points",
    "line_mask_from_edges",
    "make_pattern",
    "simulate_aerial_image",
    "EUVResult",
    "EUVStack",
    "Layer",
    "Material",
    "MO",
    "RU",
    "SI",
    "VACUUM",
    "OPCIteration",
    "OPCResult",
    "ResistParameters",
    "develop",
    "measure_cd",
    "run_opc",
    "threshold_edges_1d",
    "PIDGains",
    "SCurveProfile",
    "ServoResult",
    "StageController",
    "StageParameters",
    "simulate_stage",
]
