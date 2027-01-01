"""Pure-PyTorch Irodori-TTS-v5-Small & Semantic-DACVAE modules, evaluation, and Graph IR v2 export."""

from kiri_recipes.irodori.dacvae import EquivUpsample1d, SemanticDACVAE, Snake1d, load_semantic_dacvae
from kiri_recipes.irodori.model import (
    CfgGuidance,
    Conditions,
    IrodoriTTSv5,
    has_tags,
    load_irodori_v5,
    strip_tags,
    trim_tail,
)
from kiri_recipes.irodori.modernbert import ModernBertEncoder

__all__ = [
    "CfgGuidance",
    "Conditions",
    "EquivUpsample1d",
    "IrodoriTTSv5",
    "ModernBertEncoder",
    "SemanticDACVAE",
    "Snake1d",
    "has_tags",
    "load_irodori_v5",
    "load_semantic_dacvae",
    "strip_tags",
    "trim_tail",
]
