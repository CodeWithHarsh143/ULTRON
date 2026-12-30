import sys
from pathlib import Path

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings

client = OpenAI(api_key=settings.API_KEY, base_url=settings.BASEURL, timeout=180.0)

print("Generating response...\n")

stream = client.chat.completions.create(
    model=settings.MODEL,
    messages=[{"role": "user", "content": "Explain what an API is in 100 words."}],
    stream=True,
    max_tokens=300,
    extra_body={"think": False},
)

for chunk in stream:
    delta = chunk.choices[0].delta

    if delta.content:
        print(delta.content, end="", flush=True)

print("\n\nDone!")
