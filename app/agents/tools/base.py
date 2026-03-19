"""
base.py — Abstract base class for all agent tools.

Every tool must implement:
  - name        : unique identifier used by the registry and stored in state
  - description : human-readable summary (useful for logging and future LLM routing)
  - can_handle  : decides whether this tool should handle a given question
                  returns (True, extracted_input) or (False, "")
  - execute     : runs the tool on the extracted input, returns a string result

This contract keeps every tool self-contained.  Adding a new tool is a single
file + one registry.register() call — no other code changes needed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTool(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier, e.g. 'calculator'."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Short description of what this tool does."""

    @abstractmethod
    def can_handle(self, question: str) -> tuple[bool, str]:
        """
        Decide whether this tool should handle the question.

        Returns:
            (True, extracted_input)  — tool is appropriate; input is ready to execute.
            (False, "")              — tool cannot handle this question.

        The extracted_input is the normalised string that will be passed directly
        to execute().  Detection and extraction happen here together so that the
        regex only runs once.
        """

    @abstractmethod
    def execute(self, tool_input: str) -> str:
        """
        Run the tool and return the result as a plain string.

        Must never raise — catch all internal errors and return a user-friendly
        error string instead.  The tool_node will surface whatever this returns
        as the final answer.
        """
