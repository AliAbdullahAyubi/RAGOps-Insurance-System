
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "insurance_policy_chunks"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

TOP_K = 5
MAX_CONTEXT_CHARS = 12000


# --------------------------------------------------
# INITIALIZE COMPONENTS
# --------------------------------------------------

def initialize_components():

    if not GROQ_API_KEY:
        raise EnvironmentError(
            "GROQ_API_KEY is missing from your .env file."
        )

    print("Loading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("Connecting to Qdrant...")

    qdrant_client = QdrantClient(
        url=QDRANT_URL
    )

    if not qdrant_client.collection_exists(
        COLLECTION_NAME
    ):
        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' does not exist."
        )

    print("Initializing Groq client...")

    groq_client = Groq(
        api_key=GROQ_API_KEY
    )

    print("All components initialized successfully.")

    return embedding_model, qdrant_client, groq_client


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

def retrieve_context(
    question,
    embedding_model,
    qdrant_client
):

    print("\nSearching relevant policy passages...")

    query_text = (
        "Represent this sentence for searching relevant passages: "
        + question
    )

    query_vector = embedding_model.encode(
        query_text,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).tolist()

    search_results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=TOP_K,
        with_payload=True
    )

    retrieved_documents = []

    for rank, point in enumerate(
        search_results.points,
        start=1
    ):

        payload = point.payload or {}

        content = payload.get("content", "")

        if not content.strip():
            continue

        retrieved_documents.append({
            "source_number": rank,
            "document": payload.get("source_filename", "Unknown"),
            "page": payload.get("page_number", "Unknown"),
            "content": content,
            "score": float(point.score)
        })

    print(
        f"Retrieved {len(retrieved_documents)} relevant passages."
    )

    return retrieved_documents


# --------------------------------------------------
# BUILD CONTEXT
# --------------------------------------------------

def build_context(retrieved_documents):

    context_parts = []
    total_characters = 0

    for document in retrieved_documents:

        source_number = document["source_number"]

        source_text = (
            f"[SOURCE {source_number}]\n"
            f"Document: {document['document']}\n"
            f"Page: {document['page']}\n"
            f"Content:\n{document['content']}\n"
        )

        remaining = MAX_CONTEXT_CHARS - total_characters

        if remaining <= 0:
            break

        # Keep context within the configured character limit.
        if len(source_text) > remaining:
            source_text = source_text[:remaining]

        context_parts.append(source_text)
        total_characters += len(source_text)

    return "\n\n".join(context_parts)


# --------------------------------------------------
# GENERATE ANSWER
# --------------------------------------------------

def generate_answer(
    question,
    context,
    groq_client
):

    system_prompt = """
You are an insurance policy assistant.

Your task is to answer questions using the supplied
insurance policy context.

STRICT RULES:

1. Use only the information present in the supplied context.
2. Do not invent policy conditions, coverage, exclusions,
   limits, dates, or benefits.
3. If the context does not contain enough information,
   clearly say that the available policy passages do not
   provide sufficient information.
4. Distinguish between coverage, conditions, limitations,
   and exclusions.
5. Do not present assumptions as confirmed policy terms.
6. Cite supporting sources using [SOURCE 1], [SOURCE 2],
   etc., exactly as provided in the context.
7. Never invent a source or page number.
8. Use simple, professional language.
9. If sources appear contradictory or incomplete,
   explain the limitation instead of resolving it by guessing.
10. Remind the user that the complete policy wording and
    applicable schedule should be checked before making
    an insurance decision.

Answer format:

Answer:
Provide a clear response.

Sources:
List the source numbers and their document/page information
when relevant.
"""

    user_prompt = f"""
INSURANCE POLICY CONTEXT:

{context}

USER QUESTION:

{question}

Answer the question using the supplied context.
"""

    print("\nGenerating answer using Groq...")

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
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
        temperature=0.2,
        max_completion_tokens=1500
    )

    answer = response.choices[0].message.content

    return answer


# --------------------------------------------------
# COMPLETE RAG PIPELINE
# --------------------------------------------------

def ask_question(
    question,
    embedding_model,
    qdrant_client,
    groq_client
):

    start_time = time.perf_counter()

    retrieved_documents = retrieve_context(
        question,
        embedding_model,
        qdrant_client
    )

    if not retrieved_documents:
        return {
            "answer": (
                "I could not find relevant passages in the "
                "available insurance policy documents. "
                "Please try rephrasing your question."
            ),
            "sources": [],
            "latency_seconds": round(
                time.perf_counter() - start_time, 3
            )
        }

    context = build_context(
        retrieved_documents
    )

    answer = generate_answer(
        question,
        context,
        groq_client
    )

    total_latency = time.perf_counter() - start_time

    return {
        "answer": answer,
        "sources": retrieved_documents,
        "latency_seconds": round(total_latency, 3)
    }


# --------------------------------------------------
# INTERACTIVE CHAT
# --------------------------------------------------

def main():

    print("======================================")
    print("RAGOPS INSURANCE POLICY ASSISTANT")
    print("======================================")

    embedding_model, qdrant_client, groq_client = (
        initialize_components()
    )

    print("\nSystem ready!")
    print("Ask questions about your insurance policies.")
    print("Type 'exit' to stop.")

    while True:

        question = input(
            "\nYou: "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            print("\nClosing RAG assistant.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            result = ask_question(
                question,
                embedding_model,
                qdrant_client,
                groq_client
            )

            print("\n======================================")
            print("GENERATED ANSWER")
            print("======================================")

            print(result["answer"])

            print("\n======================================")
            print("RETRIEVED SOURCES")
            print("======================================")

            for source in result["sources"]:

                print(
                    f"\nSource {source['source_number']}: "
                    f"{source['document']}"
                )

                print("Page:", source["page"])
                print("Similarity:", round(source["score"], 4))

            print(
                "\nTotal latency:",
                result["latency_seconds"],
                "seconds"
            )

        except Exception as error:

            print("\nAn error occurred:", error)


if __name__ == "__main__":
    main()
