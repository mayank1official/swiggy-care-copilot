import re
from src.rag import retrieve

MIN_SCORE = 0.28  # Tuned on the 12 in-scope + 3 out-of-scope evaluation questions

with open("prompts/system_prompt.md", "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read().strip()

def build_prompt(query, chunks, history=""):
    if not chunks:
        ctx_block = "[INSUFFICIENT]"
    else:
        lines = []
        for c in chunks:
            tag = c.get("id", "P00")
            txt = c.get("text", "").replace("\n", " ").strip()
            lines.append(f"[{tag}] {txt}")
        ctx_block = "\n".join(lines)

    hist_block = f"\n# History\n{history}\n" if history else ""
    return (
        f"{SYSTEM_PROMPT}\n"
        f"{hist_block}\n"
        f"# Context\n{ctx_block}\n\n"
        f"# Query\n{query}\n"
    )

def mock_llm(prompt):
    m = re.search(r"# Context\n(.*?)\n\n# Query", prompt, flags=re.DOTALL)
    if not m:
        return "No policy found for this question."
    ctx = m.group(1).strip()
    if not ctx or "[INSUFFICIENT]" in ctx:
        return "No policy found for this question."

    first_line = ctx.splitlines()[0].strip()
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.*)$", first_line)
    if not tag_match:
        return "No policy found for this question."

    tag = tag_match.group(1)
    body = tag_match.group(2).strip()
    # Remove markdown policy heading prefix if present
    body = re.sub(r"^##\s*P\d+\s*-\s*[^.]*\s*", "", body).strip()
    words = body.split()
    if len(words) > 65:
        body = " ".join(words[:65]) + "..."
    return f"{body} [{tag}]"

def answer(query, min_score=MIN_SCORE):
    results = retrieve(query, k=3)
    if not results or results[0]["score"] < min_score:
        prompt = build_prompt(query, [])
    else:
        prompt = build_prompt(query, results)
    return {
        "answer": mock_llm(prompt),
        "top_score": float(results[0]["score"]) if results else 0.0,
        "top_id": results[0]["id"] if results else None,
        "prompt": prompt,
    }
