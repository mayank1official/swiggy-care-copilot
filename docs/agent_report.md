# Care Agent Report (Part E)

## 1. Explicit Tool-Routing Rule Table
| Input Pattern / Condition | Tools Called | Behavior |
|---|---|---|
| Empty / whitespace-only message | None | Polite refusal |
| Malformed order ID (fails `^ORD\d{6}$`) | None | Polite refusal explaining format |
| Valid order ID (`ORD######`) | `get_order_details` (stops if not found), else `check_delay_compensation`, `predict_refund_risk` | Grounded order + P01 + risk answer |
| Remembered order ID + late/compensation query | Same as valid order ID | Uses `session.key_facts.get("last_order_id")` |
| Memory question (name/city/last order) | `memory_key_facts` | First context chunk tagged `[MEMORY]` |
| Recall question (what was asked earlier) | `memory_recall` | Vector recall of top matching past turn |
| Policy / general care question | `search_policy` | Calls Part D `retrieve(query, k=3)` |

## 2. Validation Refusal Cases
- **Empty message:** `Please enter a non-empty message so I can help you.` | Tools called: `[]`
- **Malformed ID (`ORD00026`):** Covered in Scenario 7 below (`none` tools called).
- **Unknown ID (`ORD999999`):** Covered in Scenario 6 below (only `get_order_details` called).

## 3. 12-Turn Scripted Session Transcript
### Turn 1
- **User:** Hi, I am Aarav from Pune.
- **Answer:** . Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- **Tools Called:** `search_policy`
- **Buffer Tokens:** 6 / 150 | **Older Turns Dropped:** `False`
- **Top Recalled Turn:** turn 1 (sim=1.000)

### Turn 2
- **User:** My order ORD000266 was very late.
- **Answer:** Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 minutes. Under policy P01, compensation is INR 100. Predicted refund risk is 0.792 (high risk: True). [P01]
- **Tools Called:** `get_order_details, check_delay_compensation, predict_refund_risk`
- **Buffer Tokens:** 26 / 150 | **Older Turns Dropped:** `False`
- **Top Recalled Turn:** turn 1 (sim=0.152)

### Turn 3
- **User:** Will I get any compensation for it?
- **Answer:** Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 minutes. Under policy P01, compensation is INR 100. Predicted refund risk is 0.792 (high risk: True). [P01]
- **Tools Called:** `get_order_details, check_delay_compensation, predict_refund_risk`
- **Buffer Tokens:** 63 / 150 | **Older Turns Dropped:** `False`
- **Top Recalled Turn:** turn 2 (sim=0.113)

### Turn 4
- **User:** Also what is the refund timeline for UPI?
- **Answer:** . Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
- **Tools Called:** `search_policy`
- **Buffer Tokens:** 101 / 150 | **Older Turns Dropped:** `False`
- **Top Recalled Turn:** turn 2 (sim=0.271)

### Turn 5
- **User:** Can I use two promo codes next time?
- **Answer:** . Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
- **Tools Called:** `search_policy`
- **Buffer Tokens:** 146 / 150 | **Older Turns Dropped:** `False`
- **Top Recalled Turn:** turn 2 (sim=0.240)

### Turn 6
- **User:** How do I change my registered mobile number?
- **Answer:** . Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- **Tools Called:** `search_policy`
- **Buffer Tokens:** 146 / 150 | **Older Turns Dropped:** `True`
- **Top Recalled Turn:** turn 5 (sim=0.220)

### Turn 7
- **User:** Do Gold members get free delivery?
- **Answer:** . Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
- **Tools Called:** `search_policy`
- **Buffer Tokens:** 136 / 150 | **Older Turns Dropped:** `True`
- **Top Recalled Turn:** turn 2 (sim=0.192)

### Turn 8
- **User:** The app freezes on the cart page.
- **Answer:** . If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- **Tools Called:** `search_policy`
- **Buffer Tokens:** 123 / 150 | **Older Turns Dropped:** `True`
- **Top Recalled Turn:** turn 2 (sim=0.188)

### Turn 9
- **User:** What is the cancellation fee after the restaurant accepts?
- **Answer:** . After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
- **Tools Called:** `search_policy`
- **Buffer Tokens:** 148 / 150 | **Older Turns Dropped:** `True`
- **Top Recalled Turn:** turn 4 (sim=0.324)

### Turn 10
- **User:** Is Cash on Delivery allowed for a 2500 rupee order?
- **Answer:** . Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
- **Tools Called:** `search_policy`
- **Buffer Tokens:** 143 / 150 | **Older Turns Dropped:** `True`
- **Top Recalled Turn:** turn 7 (sim=0.420)

### Turn 11
- **User:** Remind me which order I complained about and what is my name?
- **Answer:** Your name is Aarav, you are from Pune, and the last order you complained about is ORD000266. [MEMORY]
- **Tools Called:** `none`
- **Buffer Tokens:** 149 / 150 | **Older Turns Dropped:** `True`
- **Top Recalled Turn:** turn 2 (sim=0.492)

### Turn 12
- **User:** What did I ask earlier about changing my number?
- **Answer:** Earlier in turn 6, you asked: 'How do I change my registered mobile number?' (similarity 0.555). [MEMORY]
- **Tools Called:** `none`
- **Buffer Tokens:** 148 / 150 | **Older Turns Dropped:** `True`
- **Top Recalled Turn:** turn 6 (sim=0.555)


## 4. Eight Single-Message Scenarios (Fresh Session Each)
| # | Message | Tools Called | Agent Answer | Expected |
|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | `get_order_details, check_delay_compensation, predict_refund_risk` | Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 minutes. Under policy P01, compensation is INR 100. Predicted refund risk is 0.792 (high risk: True). [P01] | delay 104, INR 100, policy P01 |
| 2 | Order ORD000047 arrived late | `get_order_details, check_delay_compensation, predict_refund_risk` | Order ORD000047 (promised 41 min, actual 99 min) had a delay of 58 minutes. Under policy P01, compensation is INR 50. Predicted refund risk is 0.472 (high risk: True). [P01] | delay 58, INR 50, policy P01 |
| 3 | ORD000009 reached after a long wait | `get_order_details, check_delay_compensation, predict_refund_risk` | Order ORD000009 (promised 37 min, actual 67 min) had a delay of 30 minutes. Under policy P01, compensation is INR 50. Predicted refund risk is 0.292 (high risk: True). [P01] | delay 30, INR 50, policy P01 |
| 4 | ORD000001 was a bit late | `get_order_details, check_delay_compensation, predict_refund_risk` | Order ORD000001 (promised 31 min, actual 60 min) had a delay of 29 minutes. Under policy P01, compensation is INR 0. Predicted refund risk is 0.176 (high risk: False). [P01] | delay 29, INR 0 |
| 5 | ORD000002 was fine, just checking the status | `get_order_details, check_delay_compensation, predict_refund_risk` | Order ORD000002 (promised 29 min, actual 37 min) had a delay of 8 minutes. Under policy P01, compensation is INR 0. Predicted refund risk is 0.082 (high risk: False). [P01] | delay 8, INR 0 |
| 6 | ORD999999 never reached me | `get_order_details` | Sorry, I could not find order ORD999999. Please check the order ID and try again. | only get_order_details called, polite refusal |
| 7 | Where is ORD00026? | `none` | Sorry, the order ID 'ORD00026' looks malformed. Please use the format ORD followed by 6 digits (e.g., ORD000266). | malformed ID rejected, no tool called |
| 8 | How long does a card refund take? | `search_policy` | . Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy used, policy P02 cited |

## 5. Single Agent vs. Multi-Agent
A single agent is the right design here because the entire workflow operates over one shared customer session, four lightweight local tools, and a deterministic `mock_llm`—splitting it would add coordination overhead and latency with no accuracy gain. I would split it into multiple agents only if the operation grew to include separate SLAs, distinct security boundaries (e.g., PII isolation), or high-volume parallel workflows such as live refund payouts. In that multi-agent setup, a **Router Agent** would classify the ticket and pass the category and order ID to either an **Order/Risk Agent** (owns order lookup, P01 math, and ML risk scoring) or a **Policy Agent** (owns RAG retrieval over `policies.md`), with a **Supervisor Agent** validating policy citations and memory before sending the final reply.
