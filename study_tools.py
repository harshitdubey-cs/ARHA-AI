
"""ARHA - AI Study Tools.

Provides multi-level explanations, MCQ generation and subject questions
through the Groq API.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Iterator


class StudyToolsError(Exception):
    """Raised when a study-tool operation fails."""


DEFAULT_GROQ_MODEL = os.getenv(
    "ARHA_GROQ_MODEL", "llama-3.3-70b-versatile"
)

VALID_LEVELS = {
    "beginner": "Beginner: explain from zero, using simple language.",
    "intermediate": "Intermediate: explain concepts, mechanisms and examples.",
    "advanced": "Advanced: rigorous, detailed and technically deep explanation.",
}

VALID_DIFFICULTIES = {"easy", "medium", "hard", "GATE-level"}


def _get_client(api_key: str | None = None):
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise StudyToolsError(
            "Groq API key missing. Set GROQ_API_KEY in environment."
        )

    try:
        from groq import Groq
        return Groq(api_key=key)
    except ImportError as exc:
        raise StudyToolsError(
            "Groq package is not installed. Install requirements.txt."
        ) from exc


def _build_context_instruction(source_context: str | None) -> str:
    if source_context and source_context.strip():
        return f"""
Use the following supplied study material as the primary source.
Do not claim that information absent from it appears in the source.
If outside knowledge is needed, clearly label it as additional knowledge.

STUDY MATERIAL:
{source_context.strip()}
"""
    return (
        "Use reliable general academic knowledge. "
        "If a fact is uncertain, say so instead of inventing it."
    )


def _chat(
    messages: list[dict[str, str]],
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 2500,
) -> str:
    client = _get_client(api_key)

    try:
        response = client.chat.completions.create(
            model=model or DEFAULT_GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        if not content:
            raise StudyToolsError("The AI returned an empty response.")
        return content.strip()
    except StudyToolsError:
        raise
    except Exception as exc:
        raise StudyToolsError(f"Groq request failed: {exc}") from exc


def stream_text(
    prompt: str,
    system_prompt: str = "You are ARHA, a precise academic tutor.",
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 2500,
) -> Iterator[str]:
    """Yield response text chunks for Streamlit st.write_stream()."""
    client = _get_client(api_key)

    try:
        stream = client.chat.completions.create(
            model=model or DEFAULT_GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        for chunk in stream:
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content
            if content:
                yield content

    except Exception as exc:
        raise StudyToolsError(f"Groq streaming request failed: {exc}") from exc


def explain_topic(
    topic: str,
    level: str = "beginner",
    source_context: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Generate a topic explanation at beginner/intermediate/advanced level."""
    topic = topic.strip()
    level = level.lower().strip()

    if not topic:
        raise StudyToolsError("Please provide a topic.")
    if level not in VALID_LEVELS:
        raise StudyToolsError(
            "Level must be beginner, intermediate or advanced."
        )

    prompt = f"""
Teach this topic: {topic}

Required depth:
{VALID_LEVELS[level]}

Teaching requirements:
1. Start with the core idea.
2. Explain concepts in a logical sequence.
3. Define technical terms when first used.
4. Use a relevant example.
5. Mention common misunderstandings.
6. End with a short recap.
7. Do not invent facts, formulas or citations.

{_build_context_instruction(source_context)}
"""

    return _chat(
        [{"role": "user", "content": prompt}],
        api_key=api_key,
        model=model,
        temperature=0.25,
        max_tokens=3000,
    )


def stream_explanation(
    topic: str,
    level: str = "beginner",
    source_context: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> Iterator[str]:
    """Stream a topic explanation for Streamlit."""
    topic = topic.strip()
    level = level.lower().strip()

    if not topic:
        raise StudyToolsError("Please provide a topic.")
    if level not in VALID_LEVELS:
        raise StudyToolsError(
            "Level must be beginner, intermediate or advanced."
        )

    prompt = f"""
Teach this topic: {topic}
Required depth: {VALID_LEVELS[level]}

Explain in a logical sequence, define technical terms, give an example,
mention common mistakes and end with a recap.

{_build_context_instruction(source_context)}
"""

    yield from stream_text(
        prompt,
        api_key=api_key,
        model=model,
        temperature=0.25,
        max_tokens=3000,
    )


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise StudyToolsError("AI returned invalid JSON.")
        try:
            result = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise StudyToolsError("AI returned invalid JSON.") from exc

    if not isinstance(result, dict):
        raise StudyToolsError("AI response must be a JSON object.")
    return result


def generate_mcqs(
    subject: str,
    topic: str,
    num_questions: int = 5,
    difficulty: str = "GATE-level",
    source_context: str | None = None,
    include_answer_key: bool = False,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    """Generate MCQs. Answers are hidden by default."""
    subject = subject.strip()
    topic = topic.strip()

    if not subject or not topic:
        raise StudyToolsError("Subject and topic are required.")
    if not 1 <= num_questions <= 20:
        raise StudyToolsError("Generate between 1 and 20 questions.")
    if difficulty not in VALID_DIFFICULTIES:
        raise StudyToolsError(
            "Difficulty must be easy, medium, hard or GATE-level."
        )

    prompt = f"""
Create exactly {num_questions} original multiple-choice questions.

Subject: {subject}
Topic: {topic}
Difficulty: {difficulty}

Requirements:
- Each question must have exactly four options labelled A, B, C and D.
- Only one option should be correct.
- Questions must test understanding, not just memorization.
- Avoid ambiguous wording.
- For GATE-level questions, include conceptual traps and careful reasoning.
- Do not copy questions from copyrighted exam papers.
- Keep the answer and explanation in the answer key.

{_build_context_instruction(source_context)}

Return ONLY valid JSON:
{{
  "questions": [
    {{
      "id": 1,
      "question": "Question text",
      "options": {{
        "A": "Option A",
        "B": "Option B",
        "C": "Option C",
        "D": "Option D"
      }},
      "correct_answer": "B",
      "explanation": "Why B is correct"
    }}
  ]
}}
"""

    raw = _chat(
        [{"role": "user", "content": prompt}],
        api_key=api_key,
        model=model,
        temperature=0.35,
        max_tokens=3500,
    )
    data = _extract_json(raw)
    raw_questions = data.get("questions", [])

    if not isinstance(raw_questions, list) or len(raw_questions) != num_questions:
        raise StudyToolsError(
            "AI did not return the requested number of MCQs. Please retry."
        )

    public_questions = []
    answer_key = []

    for index, item in enumerate(raw_questions, start=1):
        if not isinstance(item, dict):
            raise StudyToolsError("An MCQ has an invalid structure.")

        options = item.get("options", {})
        if not isinstance(options, dict) or set(options.keys()) != {"A", "B", "C", "D"}:
            raise StudyToolsError(
                f"Question {index} must contain options A, B, C and D."
            )

        correct = str(item.get("correct_answer", "")).upper()
        if correct not in {"A", "B", "C", "D"}:
            raise StudyToolsError(
                f"Question {index} has an invalid correct answer."
            )

        public_questions.append({
            "id": index,
            "question": str(item.get("question", "")),
            "options": {
                key: str(options[key])
                for key in ("A", "B", "C", "D")
            },
        })
        answer_key.append({
            "id": index,
            "correct_answer": correct,
            "explanation": str(item.get("explanation", "")),
        })

    result = {
        "subject": subject,
        "topic": topic,
        "difficulty": difficulty,
        "questions": public_questions,
        "answers_hidden": not include_answer_key,
    }

    if include_answer_key:
        result["answer_key"] = answer_key

    return result


def generate_subject_questions(
    subject: str,
    topic: str,
    num_questions: int = 5,
    difficulty: str = "GATE-level",
    question_type: str = "conceptual",
    source_context: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Generate descriptive, numerical or conceptual subject questions."""
    subject = subject.strip()
    topic = topic.strip()
    question_type = question_type.lower().strip()

    allowed_types = {"conceptual", "numerical", "descriptive", "mixed"}

    if not subject or not topic:
        raise StudyToolsError("Subject and topic are required.")
    if not 1 <= num_questions <= 20:
        raise StudyToolsError("Generate between 1 and 20 questions.")
    if difficulty not in VALID_DIFFICULTIES:
        raise StudyToolsError("Invalid difficulty level.")
    if question_type not in allowed_types:
        raise StudyToolsError(
            "Question type must be conceptual, numerical, descriptive or mixed."
        )

    prompt = f"""
Create exactly {num_questions} original academic questions.

Subject: {subject}
Topic: {topic}
Difficulty: {difficulty}
Question type: {question_type}

Requirements:
- Questions must be technically accurate and unambiguous.
- Match the requested difficulty.
- For numerical questions, provide all necessary values and units.
- Do not provide solutions or answers.
- Do not copy copyrighted exam questions.

{_build_context_instruction(source_context)}

Return ONLY valid JSON:
{{
  "questions": [
    {{
      "id": 1,
      "question": "Question text",
      "question_type": "{question_type}",
      "difficulty": "{difficulty}"
    }}
  ]
}}
"""

    raw = _chat(
        [{"role": "user", "content": prompt}],
        api_key=api_key,
        model=model,
        temperature=0.35,
        max_tokens=3000,
    )
    data = _extract_json(raw)
    questions = data.get("questions", [])

    if not isinstance(questions, list) or len(questions) != num_questions:
        raise StudyToolsError(
            "AI did not return the requested number of questions. Please retry."
        )

    return [
        {
            "id": index,
            "question": str(item.get("question", "")),
            "question_type": str(
                item.get("question_type", question_type)
            ),
            "difficulty": str(item.get("difficulty", difficulty)),
        }
        for index, item in enumerate(questions, start=1)
        if isinstance(item, dict)
    ]
