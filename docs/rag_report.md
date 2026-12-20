# Policy Retrieval & RAG Report (Part D)

## 1. Chunking Comparison
- **Section chunker (`## P01` to `## P12`):** **12** chunks (each preserves its exact policy ID and complete rule).
- **Fixed-size chunker (200 chars):** **15** chunks.

Three fixed-size chunks that cut in the middle of a word or sentence (breaking meaning and splitting thresholds away from their context):
- **F02:** `... more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.  ## P02 - Refund Timelines Approved refunds go back to the original paym...`
- **F03:** `...ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl...`
- **F04:** `...aced.  ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery...`

## 2. Embeddings & Manual Cosine Similarity
- Model: `all-MiniLM-L6-v2` (384 dimensions, asserted in code).
- Maximum absolute difference between manual `cosine_sim` and `sklearn.metrics.pairwise.cosine_similarity` across 20 pairs: **`7.10e-08`** (within `1e-6`).

## 3. Retrieval Evaluation (12 In-Scope Questions)
| Method | Hit@1 | Hit@3 |
|---|---|---|
| Section Chunker (Semantic) | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-Size Chunker (Semantic) | 11/12 (91.7%) | 12/12 (100.0%) |
| Keyword Baseline | 5/12 (41.7%) | 8/12 (66.7%) |

| # | Question | Gold | Section Top-1 | Fixed Top-1 | Keyword Top-1 |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | F05 (MISS) | P04 |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | F03 (HIT) | P05 |
| 3 | They forgot to include my raita | P03 | P03 | F04 (HIT) | P01 |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | F05 (HIT) | P04 |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | F06 (HIT) | P02 |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | F08 (HIT) | P01 |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | F09 (HIT) | P07 |
| 8 | Can I use two coupons together? | P08 | P08 | F10 (HIT) | P01 |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | F11 (HIT) | P09 |
| 10 | The app freezes whenever I open the cart | P10 | P10 | F13 (HIT) | P10 |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | F08 (HIT) | P11 |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | F15 (HIT) | P02 |

Where keyword search fails and semantic retrieval succeeds, it is typically due to a **vocabulary gap** (e.g., *"forgot"* vs *"missing"*, *"coupons"* vs *"promo codes"*, *"new SIM"* vs *"mobile number"*, *"three days"* vs *"48 hours"*).

## 4. Hallucination Check (`MIN_SCORE = 0.28`)
- **In-scope answered with correct policy ID:** 9/12
- **In-scope wrongly refused:** 1/12
- **Out-of-scope correctly refused (`No policy found for this question.`):** **3/3**

| Type | Query | Top-1 Score | Top-1 ID | Answer Preview |
|---|---|---|---|---|
| In-scope 1 | My food reached after an hour, do I get anything for the wait? | 0.4460 | P04 | `. Verified complaints receive a refund of up to 100 percent ...` |
| In-scope 2 | How long until the money is back in my bank account after cancelling? | 0.5340 | P02 | `. Wallet refunds are instant, UPI refunds take 2 to 3 busine...` |
| In-scope 3 | They forgot to include my raita | 0.3080 | P03 | `. Care will either refund the value of the affected item or ...` |
| In-scope 4 | The biryani was stone cold and soggy when it arrived | 0.2763 | P04 | `No policy found for this question....` |
| In-scope 5 | Amount debited from my UPI but the order did not go through | 0.5190 | P05 | `. If the reversal has not appeared after 48 hours, the custo...` |
| In-scope 6 | Can I pay by cash for a 3000 rupee order? | 0.5507 | P06 | `. Orders above 2000 INR must be paid online. Customers with ...` |
| In-scope 7 | I changed my mind right after placing the order, any charge? | 0.4088 | P07 | `. After the restaurant accepts the order, a cancellation fee...` |
| In-scope 8 | Can I use two coupons together? | 0.4246 | P08 | `. Expired or minimum-value-not-met codes are rejected at che...` |
| In-scope 9 | I got a new SIM and need to update my registered number | 0.4905 | P09 | `. Accounts locked after repeated failed sign-in attempts are...` |
| In-scope 10 | The app freezes whenever I open the cart | 0.5306 | P10 | `. If the problem continues, care logs a technical ticket and...` |
| In-scope 11 | Do Gold members pay delivery fee on small orders? | 0.6623 | P11 | `. Membership is granted to customers with 12 or more orders ...` |
| In-scope 12 | Nobody solved my issue for three days, who do I talk to? | 0.3322 | P03 | `. Care will either refund the value of the affected item or ...` |
| Out-of-scope 1 | What is the capital of Australia? | 0.0207 | P11 | `No policy found for this question.` |
| Out-of-scope 2 | Recommend a good laptop under 60000 rupees | 0.1381 | P10 | `No policy found for this question.` |
| Out-of-scope 3 | How do I invest in mutual funds? | 0.0462 | P02 | `No policy found for this question.` |

## 5. RAG vs. Fine-Tuning
Retrieval (RAG) is much better suited for a care policy handbook than fine-tuning because Swiggy's operational rules—like the 30-minute and 60-minute delay thresholds, refund windows, or INR 2,000 Cash on Delivery cap—change frequently. With RAG, updating a policy means editing `policies.md` and re-embedding 12 short chunks in seconds, with exact policy citations (`[P01]`–`[P12]`) and zero retraining. Fine-tuning would bake outdated numbers into model weights and risk hallucinating old rules. By contrast, a trained classifier (like Part B's XGBoost refund-risk model or Part C's ticket router) is the better tool for structured prediction and classification tasks where the model must learn statistical patterns from thousands of labelled examples rather than quote a text rule.
