"""Input validation utility for water quality measurements.

Enforces strict compliance with the nine canonical physicochemical features:
1. ph
2. Hardness
3. Solids
4. Chloramines
5. Sulfate
6. Conductivity
7. Organic_carbon
8. Trihalomethanes
9. Turbidity
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

from backend.ml.eda import CANONICAL_FEATURES

# Tuple of required canonical feature names in immutable order
CANONICAL_FEATURE_LIST = list(CANONICAL_FEATURES)
REQUIRED_FEATURE_SET = set(CANONICAL_FEATURES)


def validate_prediction_input(
    data: Any,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Validate incoming JSON prediction payload against the 9-feature canonical contract.

    Validation Rules:
    1. Body must be a JSON dictionary containing a top-level 'features' object.
    2. 'features' must be a dictionary.
    3. Exactly the nine canonical features must be present (no missing, extra, or misspelled keys).
    4. Each feature value must be:
       - A finite numeric value (int or float).
       - Null (None) or an empty string (""), representing a missing measurement.
    5. Boolean values (True, False) are strictly rejected.
    6. Non-finite values (inf, -inf, NaN string) are strictly rejected.

    Args:
        data: Parsed JSON payload from incoming request.

    Returns:
        Tuple of (validated_df, error_dict):
        - On success: (pd.DataFrame with 1 row and 9 canonical columns, None)
        - On failure: (None, dict detailing the error code, message, and field errors)
    """
    if not isinstance(data, dict):
        return None, {
            "code": "INVALID_JSON_BODY",
            "message": "Request body must be a valid JSON object.",
            "details": {},
        }

    if "features" not in data:
        return None, {
            "code": "MISSING_FEATURES_OBJECT",
            "message": "Request JSON must contain a top-level 'features' object.",
            "details": {},
        }

    features = data["features"]
    if not isinstance(features, dict):
        return None, {
            "code": "INVALID_FEATURES_STRUCTURE",
            "message": "'features' must be a JSON object mapping feature names to values.",
            "details": {},
        }

    input_keys = set(features.keys())
    missing_keys = REQUIRED_FEATURE_SET - input_keys
    unexpected_keys = input_keys - REQUIRED_FEATURE_SET

    details: Dict[str, str] = {}

    if missing_keys or unexpected_keys:
        for k in sorted(missing_keys):
            details[k] = "Missing required feature."
        for k in sorted(unexpected_keys):
            details[k] = "Unexpected or misspelled feature name."
        return None, {
            "code": "INVALID_FEATURE_KEYS",
            "message": (
                f"Feature keys mismatch: {len(missing_keys)} missing, "
                f"{len(unexpected_keys)} unexpected."
            ),
            "details": details,
        }

    cleaned_row: Dict[str, float] = {}

    for feature_name in CANONICAL_FEATURE_LIST:
        val = features[feature_name]

        # Explicitly reject booleans (isinstance(True, int) is True in Python)
        if isinstance(val, bool):
            details[feature_name] = "Expected a numeric value or null, got boolean."
            continue

        # Missing measurement representation: null or empty string
        if val is None or (isinstance(val, str) and val.strip() == ""):
            cleaned_row[feature_name] = np.nan
            continue

        # Numeric values
        if isinstance(val, (int, float, np.number)):
            fval = float(val)
            if not np.isfinite(fval):
                details[feature_name] = "Numeric value must be finite (not inf, -inf, or NaN)."
            else:
                cleaned_row[feature_name] = fval
            continue

        # Reject any other types (non-empty strings, lists, dicts, objects)
        details[feature_name] = (
            f"Expected a finite numeric value or null, got '{type(val).__name__}'."
        )

    if details:
        return None, {
            "code": "INVALID_FEATURE_VALUES",
            "message": "One or more feature values failed validation.",
            "details": details,
        }

    # Construct single-row DataFrame strictly in CANONICAL_FEATURES order
    df = pd.DataFrame([cleaned_row], columns=CANONICAL_FEATURE_LIST)
    return df, None
