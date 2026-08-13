"""Day 2 homework: summarize websites with a local open-source LLM via Ollama."""

import os
import sys

import httpx
import ollama

from scraper import fetch_website_contents

MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

system_prompt = """
You are an expert webpage summarizer.
Summarize the webpage clearly and concisely.
Focus on what the company/product does, its main features,
target users, and important benefits.
Respond in markdown.
"""

user_prompt_prefix = """
Here are the contents of a website.
Provide a short summary of this website.
If it includes news or announcements, then summarize these too.

"""


def summarize(url, model=MODEL):
    """Fetch the website at `url` and return a summary from a local Ollama model."""
    website = fetch_website_contents(url)
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_prefix + website},
        ],
    )
    return response["message"]["content"]


def main():
    urls = sys.argv[1:]
    if not urls:
        print("Usage: uv run solution.py <url> [url ...]")
        return

    for url in urls:
        print(f"\n=== {url} ===\n")
        try:
            print(summarize(url))
        except ollama.ResponseError as error:
            print(f"Ollama error: {error}")
        except httpx.ConnectError:
            print(
                "Could not connect to Ollama at http://localhost:11434 - "
                "is it running? Start it with `ollama serve`, and make sure "
                f"the model is available with `ollama pull {MODEL}`."
            )


if __name__ == "__main__":
    main()
