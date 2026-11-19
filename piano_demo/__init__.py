"""Piano Demo package."""

from piano_demo.config import (
    AppConfig,
    bootstrap_config_from_opencode,
    load_config,
    normalize_model_name,
)
from piano_demo.decision_client import (
    DecisionAnswer,
    DecisionModelError,
    DecisionQuestion,
    DecisionResponse,
    SystemOneDecisionClient,
)

__all__ = [
    "AppConfig",
    "DecisionAnswer",
    "DecisionModelError",
    "DecisionQuestion",
    "DecisionResponse",
    "SystemOneDecisionClient",
    "bootstrap_config_from_opencode",
    "load_config",
    "normalize_model_name",
]

__version__ = "0.1.0"
