# Benchmark Context — External / Different-number References (Unlimited-OCR-ROCm)

Numbers that are NOT this project's canonical platform result live here.

## External reference
| source | Overall | note |
|---|---|---|
| Baidu Unlimited-OCR paper | 93.92 | arxiv:2606.23050 — **NOT on the OmniDocBench leaderboard and not independently reproduced.** Different engine. [baidu/Unlimited-OCR](https://github.com/baidu/Unlimited-OCR) |

## Different-number references (not the platform result)
| source | Overall | note |
|---|---|---|
| README PyTorch fast path | 92.451 | self-reported (README); submitted result_record, not platform-published. 4-GPU. |
| prior baseline (torch 2.5.1+rocm6.2) | 91.97 | superseded by the fast path (same combination, older torch); documented, not a separate result |
| vLLM/ROCm serving | 22.3 | FAILING (first-token EOS ~10% pages); 150-page sample; no passing score |

## Canonical project result
See `model_card_v2.json` + the generated README block. Primary:
**linux-rocm pytorch-fast = 92.451** (`submitted` — no committed platform evidence).
