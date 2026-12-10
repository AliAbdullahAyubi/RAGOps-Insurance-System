
from groq import Groq

from services.generation.app.config import settings


def generate_with_mock(query: str, passages: list[dict]):
    """
    Development-only extractive response.
    This is NOT genuine LLM generation.
    """

    if not passages:
        return (
            "I could not find relevant information in the "
            "available insurance policy documents.",
            "mock-extractive"
        )

    first_passage = passages[0].get("text", "")

    answer = (
        "DEVELOPMENT MODE — This is an extractive response, "
        "not an LLM-generated answer.\n\n"
        "The most relevant retrieved policy passage is:\n\n"
        f"{first_passage[:2000]}\n\n"
        "Please consult the cited policy document for the "
        "complete terms and conditions."
    )

    return answer, "mock-extractive"


def generate_with_groq(
    query: str,
    passages: list[dict],
    client: Groq
):
    """
    Generate an answer using Groq and retrieved context.
    """

    context_parts = []

    remaining_chars = settings.MAX_CONTEXT_CHARS

    for index, passage in enumerate(passages, start=1):

        text = passage.get("text", "")

        if not text:
            continue

        filename = passage.get(
            "source_filename",
            "Unknown document"
        )

        page = passage.get(
            "page_number",
            "Unknown"
        )

        section = (
            f"[Source {index}]\n"
            f"Document: {filename}\n"
            f"Page: {page}\n"
            f"Content: {text}\n"
        )

        section = section[:remaining_chars]

        context_parts.append(section)

        remaining_chars -= len(section)

        if remaining_chars <= 0:
            break

    context = "\n\n".join(context_parts)

    system_prompt = """
You are an insurance policy assistant.

Answer the user's question using ONLY the supplied
insurance policy context.

Rules:
1. Do not invent insurance coverage or policy terms.
2. If the context does not contain the answer, clearly
   state that the available documents do not provide
   enough information.
3. Distinguish coverage from exclusions and conditions.
4. Explain the answer in simple, understandable language.
5. Mention relevant document names and page numbers.
6. Do not assume that a general insurance rule applies
   to the supplied policy.
"""

    user_prompt = f"""
QUESTION:
{query}

RETRIEVED INSURANCE POLICY CONTEXT:
{context}

Provide a clear answer based only on this context.
"""

    response = client.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=settings.GROQ_TEMPERATURE,
        max_tokens=settings.GROQ_MAX_TOKENS
    )

    answer = response.choices[0].message.content

    return answer, settings.GROQ_MODEL
