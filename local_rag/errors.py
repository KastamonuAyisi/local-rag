"""Exception types used across local-rag."""


class LocalRagError(Exception):
    """Base class for expected, user-facing errors."""


class ConfigError(LocalRagError):
    """Invalid or missing configuration."""


class OllamaError(LocalRagError):
    """Ollama could not be reached or returned an unusable response."""
