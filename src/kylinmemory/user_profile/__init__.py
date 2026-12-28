"""Public API for the Kylin-independent user profile module."""

from .inspection import load_profile, show_profile_markdown
from .models import InteractionMessage, UserProfile
from .prompting import render_profile_prompt
from .service import ProfileService
from .storage import EncryptedFileProfileStore, EnvironmentKeyProvider, FileKeyProvider

__all__ = [
    "EncryptedFileProfileStore",
    "EnvironmentKeyProvider",
    "FileKeyProvider",
    "InteractionMessage",
    "load_profile",
    "OpenAICompatibleProfileExtractor",
    "ProfileExtractor",
    "ProfileService",
    "render_profile_prompt",
    "show_profile_markdown",
    "UserProfile",
]


def __getattr__(name):
    if name in {"OpenAICompatibleProfileExtractor", "ProfileExtractor"}:
        from . import extractors
        return getattr(extractors, name)
    raise AttributeError(name)
