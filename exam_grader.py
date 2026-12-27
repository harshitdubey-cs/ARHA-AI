
"""ARHA - AI Exam Grader.

Uses Gemini Vision to evaluate handwritten or scanned answer sheets.
No API call is made until a grading function is called.
"""

from __future__ import annotations

import json
import os
import re
from io import BytesIO
from typing import Any

import pymupdf


class GradingError(Exception):
    """Raised when answer-sheet grading fails."""


DEFAULT_VISION_MODEL = os.getenv(
    "ARHA_VISION_MODEL", "gemini-2.5-flash"
)

MAX_PDF_PAGES = 12
MAX_IMAGE_BYTES = 15 * 1024 * 1024


def _get_api_key(api_key: str | None = None) -> str:
    try:
        import rag_engine
        return rag_engine.resolve_google_api_key(api_key)
    except ValueError as exc:
        raise GradingError(str(exc)) from exc



def _validate_questions(questions: list[dict[str, Any]]) -> list[dict]:
    if not isinstance(questions, list) or not questions:
        raise GradingError("At least one question is required.")

    cleaned = []
    seen_ids = set()

    for index, question in enumerate(questions, start=1):
        if not isinstance(question, dict):
            raise GradingError(f"Question {index} must be a dictionary.")

        question_id = str(question.get("question_id", index)).strip()
        question_text = str(question.get("question_text", "")).strip()

        try:
            max_marks = float(question.get("max_marks", 0))
        except (TypeError, ValueError):
            raise GradingError(
                f"Invalid maximum marks for question {question_id}."
            )

        if not question_text:
            raise GradingError(
                f"Question {question_id} has no question_text."
            )
        if max_marks <= 0:
            raise GradingError(
                f"Question {question_id} must have positive max_marks."
            )
        if question_id in seen_ids:
            raise GradingError(f"Duplicate question ID: {question_id}")

        seen_ids.add(question_id)
        cleaned.append({
            "question_id": question_id,
            "question_text": question_text,
            "max_marks": max_marks,
            "expected_answer": str(
                question.get("expected_answer", "")
            ).strip(),
            "marking_rubric": str(
                question.get("marking_rubric", "")
            ).strip(),
        })

    return cleaned


def _extract_json(text: str) -> dict:
    if not text:
        raise GradingError("Gemini returned an empty response.")

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise GradingError("Could not parse Gemini's grading response.")
        try:
            result = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise GradingError(
                "Gemini returned invalid JSON. Please retry."
            ) from exc

    if not isinstance(result, dict):
        raise GradingError("Grading response must be a JSON object.")

    return result


def _build_grading_prompt(
    questions: list[dict],
    step_marking: bool,
    teacher_instructions: str = "",
) -> str:
    rubric = json.dumps(questions, ensure_ascii=False, indent=2)

    step_rule = (
    "Scan ALL pages together because a student's answer may continue across multiple pages. "
    "For MCQ and Fill-in-the-blanks, award either full marks or 0 (no step marks). "
    "For Math/Theory, award marks for correct steps/formulas, but if final answer is wrong, "
    "award at most 40% marks (max 2 out of 5). Never award full marks for a wrong final answer."
    if step_marking else
    "Scan ALL pages together. Do not award marks for intermediate steps. "
    "Award full marks only when final answer is completely correct; otherwise award zero."
)

    return f"""
You are a careful academic examiner evaluating a student's handwritten
answer sheet.

Read the attached answer-sheet image(s). Match answers to the supplied
questions. Do not invent unreadable content. If handwriting is unclear,
mention that in feedback.

GRADING RULES:
1. Evaluate every supplied question separately.
2. Maximum marks must never be exceeded.
3. {step_rule}
4. Be fair, consistent and academically strict.
5. Do not assume an answer is correct merely because it looks confident.
6. Explain missing concepts or mistakes briefly.
7. If an answer is not visible, award zero and say "Answer not found".
8. Do not grade questions that were not supplied.

STEP MARKING: {"ON" if step_marking else "OFF"}

TEACHER INSTRUCTIONS:
{teacher_instructions or "No additional teacher instructions."}

QUESTIONS AND RUBRICS:
{rubric}

Return ONLY valid JSON in this exact structure:
{{
  "questions": [
    {{
      "question_id": "1",
      "awarded_marks": 0,
      "max_marks": 5,
      "final_answer_correct": false,
      "feedback": "Brief explanation",
      "step_breakdown": [
        {{
          "step": "Identified the correct formula",
          "marks": 1,
          "comment": "Correct"
        }}
      ]
    }}
  ],
  "overall_feedback": "Short overall feedback"
}}

Use numeric values for marks and boolean values for final_answer_correct.
"""


def _prepare_pdf_pages(pdf_bytes: bytes) -> list[tuple[bytes, str]]:
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise GradingError(f"Could not open PDF: {exc}") from exc

    try:
        if document.page_count == 0:
            raise GradingError("The PDF contains no pages.")
        if document.page_count > MAX_PDF_PAGES:
            raise GradingError(
                f"PDF has {document.page_count} pages. "
                f"Maximum supported in one request is {MAX_PDF_PAGES}."
            )

        pages = []
        for page_number, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(1.5, 1.5),
                alpha=False,
            )
            pages.append((pixmap.tobytes("png"), f"Page {page_number}"))
        return pages
    finally:
        document.close()


def _prepare_image(image_bytes: bytes, label: str = "Answer sheet") -> list:
    if not image_bytes:
        raise GradingError("The uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise GradingError("Image exceeds the 15 MB size limit.")

    try:
        from PIL import Image

        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()
            mime_type = Image.MIME.get(image.format, "image/jpeg")
    except Exception as exc:
        raise GradingError(
            "Unsupported or damaged image. Upload PNG or JPEG."
        ) from exc

    if mime_type not in ("image/png", "image/jpeg", "image/webp"):
        raise GradingError("Only PNG, JPEG and WEBP images are supported.")

    return [(image_bytes, label, mime_type)]


def _grade_images(
    pages: list[tuple[bytes, str, str]],
    questions: list[dict],
    step_marking: bool,
    api_key: str | None,
    model: str | None,
    teacher_instructions: str,
) -> dict:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GradingError(
            "google-genai is not installed. Install requirements.txt."
        ) from exc

    client = genai.Client(api_key=_get_api_key(api_key))
    prompt = _build_grading_prompt(
        questions, step_marking, teacher_instructions
    )

    contents = [prompt]
    for image_bytes, label, mime_type in pages:
        contents.append(f"Answer sheet: {label}")
        contents.append(
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type,
            )
        )

    try:
        response = client.models.generate_content(
            model=model or DEFAULT_VISION_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
    except Exception as exc:
        raise GradingError(f"Gemini grading request failed: {exc}") from exc

    result = _extract_json(response.text or "")
    return _validate_grading_result(result, questions, step_marking)


def _validate_grading_result(
    result: dict,
    questions: list[dict],
    step_marking: bool,
) -> dict:
    returned = result.get("questions", [])
    if not isinstance(returned, list):
        raise GradingError("Gemini returned an invalid questions list.")

    returned_by_id = {
        str(item.get("question_id", "")): item
        for item in returned if isinstance(item, dict)
    }

    validated = []
    total_awarded = 0.0
    total_maximum = 0.0

    for question in questions:
        question_id = question["question_id"]
        maximum = question["max_marks"]
        item = returned_by_id.get(question_id, {})

        try:
            awarded = float(item.get("awarded_marks", 0))
        except (TypeError, ValueError):
            awarded = 0.0

        awarded = max(0.0, min(awarded, maximum))
        final_correct = item.get("final_answer_correct") is True

        if not step_marking:
            awarded = maximum if final_correct else 0.0
        elif not final_correct:
            # A wrong final answer cannot receive more than 40%.
            # For a 5-mark question, the maximum is 2 marks.
            awarded = min(awarded, maximum * 0.4)

        breakdown = item.get("step_breakdown", [])
        if not isinstance(breakdown, list):
            breakdown = []

        validated.append({
            "question_id": question_id,
            "question_text": question["question_text"],
            "awarded_marks": round(awarded, 2),
            "max_marks": maximum,
            "final_answer_correct": final_correct,
            "feedback": str(
                item.get("feedback", "No feedback returned.")
            ),
            "step_breakdown": breakdown if step_marking else [],
        })

        total_awarded += awarded
        total_maximum += maximum

    return {
        "questions": validated,
        "total_awarded": round(total_awarded, 2),
        "total_maximum": round(total_maximum, 2),
        "percentage": round(
            (total_awarded / total_maximum) * 100, 2
        ) if total_maximum else 0.0,
        "step_marking": step_marking,
        "overall_feedback": str(
            result.get("overall_feedback", "")
        ),
    }


def grade_answer_sheet(
    image_bytes: bytes,
    questions: list[dict],
    step_marking: bool = True,
    api_key: str | None = None,
    model: str | None = None,
    teacher_instructions: str = "",
) -> dict:
    """Grade one PNG/JPEG/WEBP answer-sheet image."""
    cleaned_questions = _validate_questions(questions)
    pages = [
        (data, label, mime)
        for data, label, mime in _prepare_image(image_bytes)
    ]
    return _grade_images(
        pages, cleaned_questions, step_marking,
        api_key, model, teacher_instructions,
    )


def grade_submission(
    file_bytes: bytes,
    file_type: str,
    questions: list[dict],
    step_marking: bool = True,
    api_key: str | None = None,
    model: str | None = None,
    teacher_instructions: str = "",
) -> dict:
    """Grade a PDF or supported image upload."""
    cleaned_questions = _validate_questions(questions)
    normalized_type = file_type.lower().strip()

    if normalized_type in ("pdf", "application/pdf"):
        if not file_bytes:
            raise GradingError("The uploaded PDF is empty.")
        pdf_pages = _prepare_pdf_pages(file_bytes)
        pages = [
            (data, label, "image/png")
            for data, label in pdf_pages
        ]
    elif normalized_type in (
        "png", "jpg", "jpeg", "webp",
        "image/png", "image/jpeg", "image/webp",
    ):
        pages = [
            (data, label, mime)
            for data, label, mime in _prepare_image(file_bytes)
        ]
    else:
        raise GradingError(
            "Unsupported file type. Upload a PDF, PNG, JPEG or WEBP."
        )

    return _grade_images(
        pages, cleaned_questions, step_marking,
        api_key, model, teacher_instructions,
    )
def grade_and_save_submission(
    file_bytes: bytes,
    file_type: str,
    questions: list[dict],
    *,
    teacher_user_id: int,
    student_id: int,
    subject: str,
    file_name: str,
    step_marking: bool = True,
    api_key: str | None = None,
    model: str | None = None,
    teacher_instructions: str = "",
    teacher_notes: str | None = None,
) -> dict:
    """
    Grade an answer sheet and save the complete result to ARHA history.

    The result is saved in:
    1. grading_records
    2. The student's permanent subject-wise chat

    Existing grade_submission() remains unchanged.
    """

    if not teacher_user_id:
        raise GradingError("A valid teacher_user_id is required.")

    if not student_id:
        raise GradingError("A valid student_id is required.")

    if not subject or not subject.strip():
        raise GradingError("Subject name is required.")

    if not file_name or not file_name.strip():
        raise GradingError("Answer-sheet file name is required.")

    # Step 1: Perform normal Gemini grading.
    grading_result = grade_submission(
        file_bytes=file_bytes,
        file_type=file_type,
        questions=questions,
        step_marking=step_marking,
        api_key=api_key,
        model=model,
        teacher_instructions=teacher_instructions,
    )

    # Step 2: Save the result to the ARHA database.
    try:
        import db_manager

        saved_record = db_manager.save_grading_record(
            teacher_user_id=teacher_user_id,
            student_id=student_id,
            subject=subject.strip(),
            file_name=os.path.basename(file_name.strip()),
            total_awarded=grading_result["total_awarded"],
            total_maximum=grading_result["total_maximum"],
            result=grading_result,
            step_marking=grading_result["step_marking"],
            teacher_notes=teacher_notes,
            submission_path=None,
        )

    except Exception as exc:
        raise GradingError(
            "Answer sheet was graded, but saving the result to "
            f"ARHA history failed: {exc}"
        ) from exc

    # Step 3: Return grading result with its database record details.
    final_result = dict(grading_result)
    final_result["grading_record"] = saved_record

    return final_result
def extract_questions_from_paper(
    file_bytes: bytes,
    file_type: str,
    api_key: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Extract questions automatically from a Question Paper PDF or Image."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GradingError("google-genai is not installed.") from exc

    norm = file_type.lower().strip()
    if norm in ("pdf", "application/pdf"):
        pages = [(d, l, "image/png") for d, l in _prepare_pdf_pages(file_bytes)]
    else:
        pages = _prepare_image(file_bytes, label="Question Paper")

    client = genai.Client(api_key=_get_api_key(api_key))
    prompt = """
    Extract ALL questions from this Question Paper (including MCQ, Fill in the Blanks, Theory, and Numericals).
    Return ONLY a valid JSON list of objects with these exact keys:
    [
      {
        "question_id": "Q1",
        "question_text": "Full question text (include MCQ options if any)",
        "max_marks": 5,
        "expected_answer": "Correct answer or key formula",
        "marking_rubric": "Type (MCQ / Fill in the Blank / Math / Theory) and marking rule"
      }
    ]
    """
    contents: list[Any] = [prompt]
    for img_bytes, lbl, mime in pages:
        contents.append(lbl)
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))

    try:
        resp = client.models.generate_content(
            model=model or DEFAULT_VISION_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
    except Exception as exc:
        raise GradingError(f"Question extraction failed: {exc}") from exc

    parsed = json.loads(re.sub(r"^```(?:json)?|```$", "", (resp.text or "").strip()).strip())
    if isinstance(parsed, dict):
        parsed = parsed.get("questions", [])
    return _validate_questions(parsed)
