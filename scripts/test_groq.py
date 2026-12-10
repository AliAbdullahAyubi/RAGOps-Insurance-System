
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError("GROQ_API_KEY not found.")

print("API key loaded:", api_key[:5] + "..." + api_key[-4:])

client = Groq(api_key=api_key)

try:
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": "Say hello in one sentence."
            }
        ],
        max_completion_tokens=100
    )

    print("\nGroq API connection successful!")
    print(response.choices[0].message.content)

except Exception as error:
    print("\nGroq API request failed.")
    print("Error:", error)
