"""Model recipes for KIRI (`kiri-opt`).

Importing this package registers all recipe adapters (`chibi-asr`, `chibi-asr-v2`,
`chibi-tts`, `haas`, `irodori-tts`, `whisper`) via `kiri.kit.register_adapter`.
When installed, `kiri` also discovers them automatically through the `kiri.adapters`
entry-point group.
"""

from kiri_recipes.chibi import recipe_asr as _chibi_asr_recipe  # noqa: F401
from kiri_recipes.chibi import recipe_asr_v2 as _chibi_asr_v2_recipe  # noqa: F401
from kiri_recipes.chibi import recipe_tts as _chibi_tts_recipe  # noqa: F401
from kiri_recipes.haas import recipe as _haas_recipe  # noqa: F401
from kiri_recipes.irodori import recipe as _irodori_recipe  # noqa: F401
from kiri_recipes.whisper import recipe as _whisper_recipe  # noqa: F401

__all__ = []
