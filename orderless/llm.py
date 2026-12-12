"""Talk to a local Ollama model in two ways: write equations, or answer directly."""
from __future__ import annotations

import json
import re
import urllib.request

HOST = "http://localhost:11434"

SYMBOLIC_PROMPT = """Translate the word problem into equations. Do NOT calculate anything yourself.

Rules:
- One equation per line, using only numbers, snake_case variable names, + - * / and parentheses.
- Write the relationships stated in the problem. The unknown may appear on either side.
- Percentages may be written like 15%.
- The last line is a question mark followed by the variable that answers the question.
- Output only the equations, no explanation, no code fences.

Example problem: A bakery sells muffins for $3 each. Priya buys some muffins and a $4 coffee and spends $19. How many muffins did she buy?
Example equations:
3 * muffins + 4 = 19
? muffins

Example problem: Sam is 5 years older than Rita. The sum of their ages is 37. How old is Sam?
Example equations:
sam = rita + 5
sam + rita = 37
? sam

Problem: {question}
Equations:
"""

REPAIR_PROMPT = """Your equations could not be solved: {error}
Rewrite them following the same rules. Output only the equations.

Problem: {question}
Your previous equations:
{previous}
Corrected equations:
"""

DIRECT_PROMPT = """Solve the word problem. Think step by step, then finish with a final line of the form
ANSWER: <number>

Problem: {question}
"""


def generate(prompt: str, model: str, timeout: float = 300) -> str:
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "seed": 7}}).encode()
    req = urllib.request.Request(HOST + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = json.loads(r.read())["response"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models


def equations(question: str, model: str) -> str:
    return generate(SYMBOLIC_PROMPT.format(question=question), model)


def repair(question: str, previous: str, error: str, model: str) -> str:
    return generate(REPAIR_PROMPT.format(question=question, previous=previous, error=error), model)


NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def direct_answer(question: str, model: str) -> tuple[str, float | None]:
    text = generate(DIRECT_PROMPT.format(question=question), model)
    m = re.findall(r"ANSWER:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    nums = m or NUMBER.findall(text)
    if not nums:
        return text, None
    try:
        return text, float(nums[-1].replace(",", ""))
    except ValueError:
        return text, None
