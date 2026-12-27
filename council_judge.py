"""ARHA - Multi-Model Supreme Council & Debate Engine.

Runs multiple distinct LLMs in parallel using ThreadPoolExecutor and
synthesizes a verified final verdict through a Supreme Judge prompt.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any


GROQ_PRIMARY_MODEL = "llama-3.3-70b-versatile"
GROQ_SECONDARY_MODEL = "qwen-qwq-32b"
GEMINI_MODEL = os.getenv("ARHA_VISION_MODEL", "gemini-2.5-flash")
GROQ_PRIMARY_MODEL = "openai/gpt-oss-120b"
GROQ_SECONDARY_MODEL = "qwen/qwen3.8-27b"

def _call_groq(prompt: str, system_prompt: str, model: str) -> str:
    import chat_engine

    return chat_engine.generate_response(
        question=prompt,
        system_prompt=system_prompt,
        model=model,
        temperature=0.25,
        max_tokens=2048,
    )


def _call_gemini(prompt: str, system_prompt: str) -> str:
    import rag_engine
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=rag_engine.resolve_google_api_key())
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[prompt],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.25,
        ),
    )
    return (response.text or "").strip()


def run_supreme_council(
    question: str,
    context: str | None = None,
    language: str = "Hinglish",
) -> dict[str, Any]:
    """
    Query Gemini, Llama-3.3-70B, and Qwen in parallel, then synthesize
    one authoritative Supreme Judge verdict.
    """
    base_system = (
        f"You are an expert academic and technical advisor. Respond clearly in {language}. "
        "Do not invent facts. Be accurate, structured, and concise."
    )

    full_prompt = question
    if context and context.strip():
        full_prompt = f"REFERENCE CONTEXT:\n{context.strip()}\n\nUSER QUESTION:\n{question}"

    tasks = {
        "Llama-3.3-70B (Groq)": lambda: _call_groq(full_prompt, base_system, GROQ_PRIMARY_MODEL),
        "Qwen-32B (Groq)": lambda: _call_groq(full_prompt, base_system, GROQ_SECONDARY_MODEL),
        "Gemini-2.5-Flash (Google)": lambda: _call_gemini(full_prompt, base_system),
    }

    individual_responses: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=3) as executor:
        future_map = {executor.submit(fn): name for name, fn in tasks.items()}
        for future in as_completed(future_map):
            model_name = future_map[future]
            try:
                individual_responses[model_name] = future.result()
            except Exception as exc:
                individual_responses[model_name] = f"[Model unavailable: {exc}]"

    valid_outputs = "\n\n".join(
        f"=== {name} ===\n{ans}"
        for name, ans in individual_responses.items()
        if not ans.startswith("[Model unavailable:")
    )

    if not valid_outputs:
        raise RuntimeError("All council models failed. Check your Groq and Gemini API keys.")

    judge_prompt = f"""
You are the SUPREME AI JUDGE. Three distinct AI models answered the same user query below.
Compare their answers, eliminate any hallucinations or weak points, combine their best insights,
and produce ONE final, crystal-clear, authoritative answer in {language}.

USER QUERY:
{question}

MODEL RESPONSES:
{valid_outputs}

Provide ONLY the final synthesized verdict clearly formatted with bullet points or steps.
"""

    final_verdict = _call_groq(
        judge_prompt,
        "You are an impartial Supreme AI Judge synthesizing multi-model outputs.",
        GROQ_PRIMARY_MODEL,
    )

    return {
        "final_verdict": final_verdict,
        "individual_responses": individual_responses,
    }


def run_agent_debate(topic: str, language: str = "Hinglish") -> dict[str, str]:
    """
    Run a 3-stage structured debate: Proposer -> Critic -> Final Verdict.
    """
    proposer = _call_groq(
        f"Present the strongest, well-reasoned arguments IN FAVOR of / solution for: {topic}",
        f"You are Agent A (The Proposer). Respond in {language} with sharp logical points.",
        GROQ_PRIMARY_MODEL,
    )

    critic = _call_gemini(
        f"TOPIC: {topic}\n\nPROPOSER'S ARGUMENT:\n{proposer}\n\n"
        "Act as a strict Devil's Advocate. Identify flaws, hidden risks, edge cases, and counter-arguments.",
        f"You are Agent B (The Critic). Respond in {language} objectively and rigorously.",
    )

    verdict = _call_groq(
        f"TOPIC: {topic}\n\nPROPOSER:\n{proposer}\n\nCRITIC:\n{critic}\n\n"
        "Weigh both sides fairly and give a balanced, practical final conclusion.",
        f"You are Agent C (The Moderator & Judge). Respond in {language}.",
        GROQ_PRIMARY_MODEL,
    )

    return {
        "proposer": proposer,
        "critic": critic,
        "verdict": verdict,
    }
