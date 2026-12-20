# Ticket Text Classification Report (Part C)

## 1. Text Cleaning & Stemming Examples
Technique chosen: **Stemming** (lightweight rule-based suffix stripper). It suits a fast care-routing task because it collapses inflections like *delayed/delaying* and *refunded/refunds* into consistent root tokens with zero external dictionary overhead.

Three words where stemming differs from lemmatization:
1. `delivery` -> stem: `deliver` (lemma: `delivery`)
2. `freezing` -> stem: `freez` (lemma: `freeze`)
3. `complaints` / `cancelled` -> stem: `cancel` (lemma: `cancel`)

| Original Ticket | Cleaned Tokens |
|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | `i was promised a refund but nothing has come back to my account very disappointed` |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | `got paneer instead of chicken wrong item delivered this is urgent` |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | `card was charged and the app says payment pending this is urgent` |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | `incomplete order delivered the raita is absent` |
| order delayed by almost an hour, nobody is updating me, thanks | `order delayed by almost an hour nobody is updating me thanks` |


## 2. Bag of Words & TF-IDF Matrices
- **Vocabulary size:** 173
- **Bag-of-Words shape:** (900, 173) | **Zero cells:** 96.19%
- **TF-IDF shape:** (900, 173) | **Zero cells:** 96.19%

### Manual TF-IDF Calculation (`doc_index=0`, term=`refund`)
- Document tokens (5 total): `['promis', 'refund', 'come', 'account', 'disappoint']`
- **TF** = count(`refund`) / total terms = 1 / 5 = **0.200000**
- **IDF** = ln(N / df) = ln(900 / 129) = **1.942582**
- **TF-IDF** = 0.200000 * 1.942582 = **0.388516**

Top 5 highest-scoring terms in ticket `0`:
- `come`: `0.716704`
- `promis`: `0.562682`
- `account`: `0.522548`
- `disappoint`: `0.507943`
- `refund`: `0.388516`

## 3. Class Balance
| Category | Count |
|---|---|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## 4. Classifier 1: TF-IDF + Logistic Regression
- **Test Macro-F1:** **0.9500**

### Confusion Matrix (6x6)
| Actual \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| **app_or_account** | 28 | 0 | 1 | 1 | 0 | 0 |
| **food_quality** | 1 | 28 | 0 | 0 | 0 | 1 |
| **late_delivery** | 1 | 0 | 29 | 0 | 0 | 0 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 |
| **refund_status** | 1 | 0 | 0 | 1 | 27 | 1 |
| **wrong_or_missing_item** | 0 | 0 | 1 | 0 | 0 | 29 |


## 5. Classifier 2: `all-MiniLM-L6-v2` (384-dim) + PyTorch MLP
- **Architecture:** `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`
- **Loss / Optimizer:** `CrossEntropyLoss` + `Adam(lr=0.005, weight_decay=1e-4)` for **120 epochs**
- **Regularization:** Dropout (`p=0.3`) and weight decay (`1e-4`) prevent the MLP from memorizing the 720 training tickets.
- **Test Macro-F1:** **0.9779**

### Training Loss Curve (Every 10 Epochs)
| Epoch | Training Loss |
|---|---|
| 10 | 1.0923 |
| 20 | 0.3111 |
| 30 | 0.1382 |
| 40 | 0.0811 |
| 50 | 0.0563 |
| 60 | 0.0377 |
| 70 | 0.0266 |
| 80 | 0.0243 |
| 90 | 0.0228 |
| 100 | 0.0206 |
| 110 | 0.0194 |
| 120 | 0.0178 |

The training loss drops smoothly toward zero over 120 epochs while test macro-F1 remains high, indicating strong separation with mild overfitting to training patterns as loss approaches zero.

### Confusion Matrix (6x6)
| Actual \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| **app_or_account** | 29 | 0 | 0 | 1 | 0 | 0 |
| **food_quality** | 0 | 29 | 0 | 0 | 1 | 0 |
| **late_delivery** | 1 | 0 | 29 | 0 | 0 | 0 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 |
| **refund_status** | 1 | 0 | 0 | 0 | 29 | 0 |
| **wrong_or_missing_item** | 0 | 0 | 0 | 0 | 0 | 30 |


## 6. Classifier Comparison & Error Analysis
| Category | TF-IDF + LogReg F1 | MiniLM + PyTorch MLP F1 |
|---|---|---|
| app_or_account | 0.9180 | 0.9508 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9474 | 0.9667 |
| wrong_or_missing_item | 0.9508 | 1.0000 |
| **Macro-F1** | **0.9500** | **0.9779** |


### Misclassified Test Tickets
| Classifier | Ticket Text | True Category | Predicted | Likely Cause |
|---|---|---|---|---|
| TF-IDF + LogReg | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | `refund_status` | `wrong_or_missing_item` | Cross-category distractor clause (`, also ...`) creates competing keyword signals. |
| TF-IDF + LogReg | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | `refund_status` | `payment_failure` | Cross-category distractor clause (`, also ...`) creates competing keyword signals. |
| TF-IDF + LogReg | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | `refund_status` | `app_or_account` | Cross-category distractor clause (`, also ...`) creates competing keyword signals. |
| TF-IDF + LogReg | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | `wrong_or_missing_item` | `late_delivery` | Cross-category distractor clause (`, also ...`) creates competing keyword signals. |
| TF-IDF + LogReg | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART | `food_quality` | `app_or_account` | Cross-category distractor clause (`, also ...`) creates competing keyword signals. |


**Chosen Router for Parts E & F:** **TF-IDF + Logistic Regression** (`models/ticket_tfidf_v1.pkl`) because it is fast, lightweight, deterministic, interpretable, and achieves strong macro-F1 on short care tickets.
