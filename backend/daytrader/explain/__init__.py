"""Plain-English explanations of proposals (#18): Ollama, grounded in the decision trail,
with a deterministic template fallback."""

from .facts import Facts, from_proposal
from .ollama import OllamaClient, OllamaError
from .service import Explanation, build_prompt, explain, explain_and_store, store
from .validate import check
from .worker import ExplainWorker

__all__ = [
    "ExplainWorker",
    "Explanation",
    "Facts",
    "OllamaClient",
    "OllamaError",
    "build_prompt",
    "check",
    "explain",
    "explain_and_store",
    "from_proposal",
    "store",
]
