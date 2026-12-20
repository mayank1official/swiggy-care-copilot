import re
from src.text import classify_ticket
from src.tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy,
)
from src.llm import build_prompt, mock_llm
from src.memory import Memory

VALID_OID_RE = re.compile(r"\b(ORD\d{6})\b", flags=re.IGNORECASE)
ANY_OID_RE = re.compile(r"\b(ORD\d+)\b", flags=re.IGNORECASE)

def run_agent(message, session=None):
    if session is None:
        session = Memory()

    trace = []

    # 1. PERCEIVE
    raw = str(message) if message is not None else ""
    if not raw.strip():
        ans = "Please enter a non-empty message so I can help you."
        session.add_user_turn(raw)
        session.add_ai_turn(ans)
        return {"answer": ans, "trace": trace, "tools_called": []}

    # Check for malformed order IDs (e.g. ORD00026) BEFORE adding/acting
    any_oids = ANY_OID_RE.findall(raw)
    valid_oids = [o.upper() for o in VALID_OID_RE.findall(raw)]
    malformed = [o for o in any_oids if o.upper() not in valid_oids]

    session.add_user_turn(raw)
    hist_view, buf_tokens, turns_dropped = session.history_for_prompt()
    history_str = "\n".join(f"{t['role']}: {t['text']}" for t in hist_view)
    recalled = session.recall(raw, k=2, exclude_current=True)

    if malformed:
        ans = f"Sorry, the order ID '{malformed[0]}' looks malformed. Please use the format ORD followed by 6 digits (e.g., ORD000266)."
        session.add_ai_turn(ans)
        return {
            "answer": ans,
            "trace": trace,
            "tools_called": [],
            "buffer_tokens": buf_tokens,
            "turns_dropped": turns_dropped,
            "recalled": recalled,
        }

    category, confidence = classify_ticket(raw)
    lower = raw.lower()
    order_id = valid_oids[0] if valid_oids else None

    # 2. REASON
    is_remind_facts = any(p in lower for p in ["remind me", "what is my name", "which order i complained", "my name"])
    is_recall_prev = any(p in lower for p in ["what did i ask earlier", "asked earlier", "earlier about"])
    is_late_or_comp = any(p in lower for p in ["late", "delay", "compensation", "credit", "promised", "wait", "arrived", "reached"])
    is_policy_q = any(p in lower for p in [
        "refund timeline", "how long", "upi", "card refund", "promo", "coupon",
        "cancel", "cancellation", "cash on delivery", "cod", "gold member",
        "mobile number", "change my", "freeze", "crash", "policy", "allowed", "free delivery"
    ]) or (not order_id and not is_remind_facts and not is_recall_prev)

    # Use remembered order_id if user asks about lateness/compensation without repeating it
    if not order_id and is_late_or_comp and session.key_facts.get("last_order_id"):
        order_id = session.key_facts.get("last_order_id")

    tools_called = []
    context_chunks = []

    # 3. ACT & 4. OBSERVE
    if is_remind_facts:
        name = session.key_facts.get("name", "unknown")
        city = session.key_facts.get("city", "unknown")
        last_oid = session.key_facts.get("last_order_id", "none")
        obs = {"name": name, "city": city, "last_order_id": last_oid}
        trace.append({
            "thought": "User is asking for remembered key facts from earlier in the session.",
            "action": "memory_key_facts",
            "action_input": {},
            "observation": obs,
        })
        fact_txt = f"Your name is {name}, you are from {city}, and the last order you complained about is {last_oid}."
        context_chunks.append({"id": "MEMORY", "text": fact_txt})

    elif is_recall_prev:
        if recalled:
            top_rec = recalled[0]
            obs = {"recalled_turn": top_rec["turn"], "text": top_rec["text"], "score": round(top_rec["score"], 4)}
            trace.append({
                "thought": "User is asking about a previous question; use vector memory recall.",
                "action": "memory_recall",
                "action_input": {"query": raw},
                "observation": obs,
            })
            rec_txt = f"Earlier in turn {top_rec['turn']}, you asked: '{top_rec['text']}' (similarity {top_rec['score']:.3f})."
            context_chunks.append({"id": "MEMORY", "text": rec_txt})
        else:
            context_chunks.append({"id": "MEMORY", "text": "No earlier matching question was found in memory."})

    elif order_id:
        # Always call get_order_details first
        d_thought = f"Valid order ID {order_id} detected (category={category}). Look up order details first."
        details = get_order_details(order_id)
        tools_called.append("get_order_details")
        trace.append({
            "thought": d_thought,
            "action": "get_order_details",
            "action_input": {"order_id": order_id},
            "observation": details,
        })

        if "error" in details:
            # Stop immediately on not-found error: do NOT call any other tool
            ans = f"Sorry, I could not find order {order_id}. Please check the order ID and try again."
            session.add_ai_turn(ans)
            return {
                "answer": ans,
                "trace": trace,
                "tools_called": tools_called,
                "buffer_tokens": buf_tokens,
                "turns_dropped": turns_dropped,
                "recalled": recalled,
            }

        comp = check_delay_compensation(order_id)
        tools_called.append("check_delay_compensation")
        trace.append({
            "thought": f"Check late-delivery compensation for {order_id} under policy P01.",
            "action": "check_delay_compensation",
            "action_input": {"order_id": order_id},
            "observation": comp,
        })

        risk = predict_refund_risk(order_id)
        tools_called.append("predict_refund_risk")
        trace.append({
            "thought": f"Estimate refund risk for {order_id} using model_v2.",
            "action": "predict_refund_risk",
            "action_input": {"order_id": order_id},
            "observation": risk,
        })

        summary = (
            f"Order {order_id} (promised {details['promised_eta_min']} min, actual {details['actual_delivery_min']} min) "
            f"had a delay of {comp['delay_min']} minutes. Under policy {comp['policy_id']}, compensation is INR {comp['compensation_inr']}. "
            f"Predicted refund risk is {risk['risk_probability']:.3f} (high risk: {risk['high_risk']})."
        )
        context_chunks.append({"id": comp["policy_id"], "text": summary})

    elif is_policy_q:
        pol = search_policy(raw)
        tools_called.append("search_policy")
        trace.append({
            "thought": f"Policy/general care question detected (category={category}). Search policy handbook.",
            "action": "search_policy",
            "action_input": {"query": raw},
            "observation": [{"id": r["id"], "score": round(r["score"], 4)} for r in pol["results"]],
        })
        context_chunks.extend(pol["results"])

    else:
        name = session.key_facts.get("name")
        greeting = f"Hi {name}! How can I help you with your Swiggy order or a policy question today?" if name else "Hi! How can I help you with your Swiggy order or a policy question today?"
        context_chunks.append({"id": "MEMORY", "text": greeting})

    prompt = build_prompt(raw, context_chunks, history=history_str)
    ans = mock_llm(prompt)
    session.add_ai_turn(ans)

    return {
        "answer": ans,
        "trace": trace,
        "tools_called": tools_called,
        "buffer_tokens": buf_tokens,
        "turns_dropped": turns_dropped,
        "recalled": recalled,
    }
