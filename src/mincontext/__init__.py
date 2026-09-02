"""MinContext: shrink a failing LLM or agent context to a minimal reproducer.

Give it a failing interaction and a machine-checkable definition of the failure, and it
hands back the smallest context that still breaks, packaged so a stranger can re-run it.

The reduction algorithm is published prior art (Zeller & Hildebrandt's ddmin; ND3MIN from
Clapp et al., FSE 2016; applied to LLMs by Zhu et al., ICSE 2026). See NOVELTY.md.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
