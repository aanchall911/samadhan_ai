# Evaluation

## 1. Routing: train on other languages, test on the held-out one

| Held-out | n | Accuracy (all) | Auto-routed | Accuracy (auto only) |
|---|---|---|---|---|
| bn | 21 | 5% | 0% | 0% |
| en | 21 | 52% | 10% | 100% |
| en-typo (messy) | 3 | 100% | 67% | 100% |
| hi | 21 | 52% | 10% | 100% |
| hi-Latn (messy) | 8 | 38% | 12% | 100% |
| mix (messy) | 5 | 20% | 60% | 33% |
| mr | 21 | 62% | 10% | 100% |
| ta | 21 | 10% | 0% | 0% |
| **all** | 121 | 37% | 10% | 83% |

### 1b. Accuracy by department (all held-out folds pooled)

| Department | n | Correct | Accuracy |
|---|---|---|---|
| Education | 12 | 4 | 33% |
| Electricity | 17 | 7 | 41% |
| Health | 17 | 6 | 35% |
| Ration | 12 | 5 | 42% |
| Roads | 17 | 6 | 35% |
| Sanitation | 17 | 6 | 35% |
| Transport | 11 | 4 | 36% |
| Water | 18 | 7 | 39% |

### 1c. Messy input (typos, Hinglish in Roman letters, code-mixing)

- Router trained only on clean complaints in bn, en, hi, mr, ta.
- Routing accuracy on messy complaints: **62%** (10/16)
- Auto-routed without human review: **12%**
- These rows share a group id with their clean translations, so they also test duplicate detection across scripts (Devanagari vs Roman).

## 2. Cross-lingual duplicates (same complaint filed in another language)

- Nearest other-language neighbour is the same complaint: **37%** (P@1)

### 2b. Threshold sweep

| Threshold | Flagged pairs | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.60 | 4 | 100% | 1% | 1% |
| 0.65 | 4 | 100% | 1% | 1% |
| 0.70 | 4 | 100% | 1% | 1% |
| 0.75 | 0 | 0% | 0% | 0% |
| 0.80 | 0 | 0% | 0% | 0% |
| 0.85 **(config)** | 0 | 0% | 0% | 0% |
| 0.90 | 0 | 0% | 0% | 0% |
| 0.95 | 0 | 0% | 0% | 0% |

_Caveat: rows sharing a group id are translations of one complaint, so section 2 is a smoke test of cross-lingual matching rather than a real-world spam rate._