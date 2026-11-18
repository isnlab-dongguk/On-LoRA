"""Frozen LLM baseline: the backbone alone, without any adapter (no per-request work, nothing resident beyond
the backbone)."""
from methods import Method


def build(base):
    M = Method()
    M.model, M.resident = base, []
    return M
