"""WarpWeft-SSL — self-supervised fabric anomaly detection."""

__version__ = "0.9.0"

from warpweft.models.mae import MaskedAutoencoderViT
from warpweft.anomaly.scorer import MAEAnomalyScorer

__all__ = ["MaskedAutoencoderViT", "MAEAnomalyScorer", "__version__"]
