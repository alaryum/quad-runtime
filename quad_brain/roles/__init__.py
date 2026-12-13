"""Small, data-driven QUAD role prompt renderer."""

from .renderer import PROTOCOL_VERSION, ROLE_REGISTRY_PATH, load_registry, render_role_prompt

__all__ = ["PROTOCOL_VERSION", "ROLE_REGISTRY_PATH", "load_registry", "render_role_prompt"]
