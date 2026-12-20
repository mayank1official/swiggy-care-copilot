import re
from src.rag import get_embedder, cosine_sim

MAX_CONTEXT_TOKENS = 150

class Memory:
    """Stores conversation buffer, extracted key facts, and vector memory of user turns."""

    def __init__(self):
        self.buffer = []        # list of {"role": "user"|"AI", "text": str}
        self.key_facts = {}     # {"name": ..., "city": ..., "last_order_id": ...}
        self.vector_mem = []    # list of {"turn": int, "text": str, "embedding": np.ndarray}
        self.user_turn_count = 0

    def add_user_turn(self, text):
        self.user_turn_count += 1
        self.buffer.append({"role": "user", "text": text})
        self._extract_facts(text)
        emb = get_embedder().encode([text], show_progress_bar=False)[0]
        self.vector_mem.append({
            "turn": self.user_turn_count,
            "text": text,
            "embedding": emb,
        })

    def add_ai_turn(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def _extract_facts(self, text):
        # Name: "I am <Name>" or "My name is <Name>"
        m_name = re.search(r"\b(?:I am|my name is)\s+([A-Z][a-z]+)", text, flags=re.IGNORECASE)
        if m_name:
            self.key_facts["name"] = m_name.group(1).capitalize()
        # City: "from <City>"
        m_city = re.search(r"\bfrom\s+([A-Z][a-z]+)", text, flags=re.IGNORECASE)
        if m_city:
            self.key_facts["city"] = m_city.group(1).capitalize()
        # Valid order ID: ORD + exactly 6 digits
        m_oid = re.search(r"\b(ORD\d{6})\b", text, flags=re.IGNORECASE)
        if m_oid:
            self.key_facts["last_order_id"] = m_oid.group(1).upper()

    def recall(self, query, k=2, exclude_current=True):
        if not self.vector_mem:
            return []
        pool = self.vector_mem[:-1] if (exclude_current and len(self.vector_mem) > 1) else self.vector_mem
        q_emb = get_embedder().encode([query], show_progress_bar=False)[0]
        scored = []
        for item in pool:
            sim = cosine_sim(q_emb, item["embedding"])
            scored.append({"turn": item["turn"], "text": item["text"], "score": sim})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self, max_tokens=MAX_CONTEXT_TOKENS):
        selected = []
        total_tokens = 0
        for turn in reversed(self.buffer):
            toks = len(turn["text"].split())
            if total_tokens + toks > max_tokens and selected:
                break
            selected.append(turn)
            total_tokens += toks
        selected.reverse()
        dropped = len(selected) < len(self.buffer)
        return selected, total_tokens, dropped
