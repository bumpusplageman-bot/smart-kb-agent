"""Agent tools for extended capabilities."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime


@dataclass
class ToolResult:
    """Result from a tool execution."""

    tool_name: str
    output: str
    success: bool = True


class ToolRegistry:
    """Registry and executor for Agent tools."""

    def __init__(self):
        self._tools: dict[str, callable] = {
            "summarize": self._tool_summarize,
            "extract_keywords": self._tool_extract_keywords,
            "calculate": self._tool_calculate,
            "get_current_time": self._tool_get_time,
            "format_answer": self._tool_format_answer,
        }

    @property
    def tool_definitions(self) -> list[dict]:
        """Return tool definitions for LLM function calling."""
        return [
            {
                "name": "summarize",
                "description": "Summarize a long piece of text into key points.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text to summarize"},
                        "max_points": {
                            "type": "integer",
                            "description": "Maximum number of key points",
                            "default": 5,
                        },
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "extract_keywords",
                "description": "Extract key terms and entities from text.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Input text"},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "calculate",
                "description": "Evaluate a mathematical expression safely.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Math expression to evaluate",
                        },
                    },
                    "required": ["expression"],
                },
            },
            {
                "name": "get_current_time",
                "description": "Get the current date and time.",
                "input_schema": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "format_answer",
                "description": "Format retrieved content into a structured answer with sources.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Raw content"},
                        "sources": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Source file paths",
                        },
                    },
                    "required": ["content", "sources"],
                },
            },
        ]

    def execute(self, tool_name: str, arguments: dict) -> ToolResult:
        """Execute a tool by name."""
        if tool_name not in self._tools:
            return ToolResult(
                tool_name=tool_name,
                output=f"Unknown tool: {tool_name}",
                success=False,
            )

        try:
            output = self._tools[tool_name](**arguments)
            return ToolResult(tool_name=tool_name, output=output, success=True)
        except Exception as e:
            return ToolResult(
                tool_name=tool_name,
                output=f"Tool error: {str(e)}",
                success=False,
            )

    def _tool_summarize(self, text: str, max_points: int = 5) -> str:
        """Simple extractive summarization."""
        sentences = re.split(r"[.。!！?？\n]+", text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        key_points = sentences[:max_points]
        return "\n".join(f"• {point}" for point in key_points)

    def _tool_extract_keywords(self, text: str) -> str:
        """Extract keywords using simple frequency analysis."""
        # Remove common stop words and extract meaningful tokens
        words = re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]{3,}", text)
        freq: dict[str, int] = {}
        for w in words:
            w_lower = w.lower()
            freq[w_lower] = freq.get(w_lower, 0) + 1

        sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        top_keywords = [w for w, _ in sorted_words[:15]]
        return ", ".join(top_keywords)

    def _tool_calculate(self, expression: str) -> str:
        """Safely evaluate a math expression."""
        # Only allow safe math operations
        allowed = set("0123456789+-*/().% ")
        if not all(c in allowed for c in expression):
            return "Error: Expression contains invalid characters"

        try:
            result = eval(expression)  # Safe due to character whitelist
            return str(result)
        except Exception as e:
            return f"Calculation error: {e}"

    def _tool_get_time(self) -> str:
        """Return current timestamp."""
        now = datetime.now()
        return now.strftime("%Y-%m-%d %H:%M:%S")

    def _tool_format_answer(self, content: str, sources: list[str]) -> str:
        """Format content with source citations."""
        formatted = content.strip()
        if sources:
            formatted += "\n\n---\n**参考来源：**\n"
            for i, src in enumerate(sources, 1):
                formatted += f"{i}. `{src}`\n"
        return formatted
