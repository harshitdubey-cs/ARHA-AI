"""ARHA - Visual Mind-Map & Slide Explainer Engine.

Generates clean Mermaid.js mind maps and 4-slide visual breakdowns
with zero heavy local dependencies.
"""

from __future__ import annotations

import json
import re
from typing import Any


def generate_mermaid_mindmap(topic: str, context: str | None = None) -> str:
    """Generate clean Mermaid.js mindmap syntax for a topic or PDF context."""
    import chat_engine

    source_block = f"\nUSE THIS DOCUMENT CONTEXT:\n{context[:6000]}" if context else ""

    prompt = f"""
Create a clear, well-structured Mermaid.js mindmap for: "{topic}"
{source_block}

STRICT MERMAID SYNTAX RULES:
1. Start with exact keyword: mindmap
2. Second line must be indented with 2 spaces: root((Main Topic))
3. Use 2 spaces per indentation level for branches and sub-branches (maximum 3 levels deep).
4. Keep node labels short (2 to 5 words max) and NEVER use parentheses (), brackets [], quotes, or special symbols inside node text.
5. Return ONLY the raw Mermaid code without ```mermaid markdown fences.
"""

    raw = chat_engine.generate_response(
        question=prompt,
        system_prompt="You output strictly valid Mermaid.js mindmap syntax only.",
        temperature=0.2,
        max_tokens=1000,
    )

    cleaned = re.sub(r"^```(?:mermaid)?\s*", "", raw.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    if not cleaned.startswith("mindmap"):
        cleaned = f"mindmap\n  root(({re.sub(r'[^a-zA-Z0-9 ]', '', topic)[:30]}))\n    Key Concepts\n    Applications"

    return cleaned


def generate_visual_slides(topic: str, language: str = "Hinglish") -> list[dict[str, str]]:
    """
    Break a complex topic into 4 structured visual slides with
    speaker narration script (lightweight video-lecture alternative).
    """
    import chat_engine

    prompt = f"""
Explain the topic "{topic}" as a 4-slide mini presentation in {language}.

Return ONLY a valid JSON list of exactly 4 slide objects:
[
  {{
    "slide_number": 1,
    "title": "Short Slide Title",
    "bullet_points": ["Point 1", "Point 2", "Point 3"],
    "diagram_ascii": "Simple text flow e.g. Input -> Process -> Output",
    "narration": "2-3 natural spoken sentences explaining this slide clearly"
  }}
]
"""

    raw = chat_engine.generate_response(
        question=prompt,
        system_prompt="You are an expert visual educator. Return strictly valid JSON.",
        temperature=0.3,
        max_tokens=2000,
    )

    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        slides = json.loads(cleaned)
        if isinstance(slides, list) and slides:
            return slides
    except json.JSONDecodeError:
        pass

    return [
        {
            "slide_number": 1,
            "title": topic,
            "bullet_points": ["Core definition", "Key mechanism", "Real-world use case"],
            "diagram_ascii": "Concept -> Working -> Result",
            "narration": f"Let us understand the core concepts of {topic} step by step.",
        }
    ]
