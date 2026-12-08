# DSAI 582 – Assignment 1

Can Deniz Yıldız (2026705036), DSAI 582 Agentic AI, Boğaziçi University.

Qwen2.5-0.5B-Instruct (frozen weights) on GSM8K (`main`):

- **Q1**: zero-shot, four-shot, self-consistency (4 samples, majority vote) and initial solution + one reflection/revision call.
- **Q2**: a tool-using agent with a restricted calculator (AST whitelist, no `eval`/`exec`, at most 3 calls per question). `calculator_agent` (v1) is the final agent; `calculator_agent_v2` is the revised version reported as an ablation.
- **Q3**: written critique of Ferber et al. (Nature, 2026), in the report only.

Splits (1-based): development = train 1–10, demonstrations = train 11–14, test = test 1–30. Reference solutions are used only for scoring.

## Files

| Path | Content |
| --- | --- |
| `a1_gsm8k.py` | all methods, the calculator, the agent loop and scoring (one file) |
| `A1_Colab.ipynb` | runs every method on dev and test and downloads `a1_results.zip` |
| `A1_Colab_agent_v2.ipynb` | runs only the v2 agent (dev and test) |
| `results/{dev,test}/<method>.jsonl` | per-question outputs, extracted answer, correctness, generated tokens, model calls; agent transcripts |
| `results/{dev,test}/summary*.json` / `.md` | the tables in the report |
| `results/provenance/` | the exact script copies and package versions of the two Colab runs |
| `DSAI582_Assignment1_Report_Can_Deniz_Yildiz_2026705036.pdf` | the report |

## How to run

**Google Colab (what was used):** open `A1_Colab.ipynb` in Colab, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. On a T4 the whole run (dev + test, all six methods) takes about 5 minutes.

**Locally / on TRUBA** (Python ≥ 3.10, a GPU is optional):

```bash
pip install torch "transformers>=4.45" accelerate datasets
python a1_gsm8k.py --split dev    # development questions
python a1_gsm8k.py --split test   # final evaluation
python a1_gsm8k.py --split test --methods calculator_agent_v2   # v2 agent only
```

Outputs are written to `results/<split>/`. Settings: greedy decoding (max 512 new tokens; 256 per agent turn); self-consistency temperature 0.7, top-p 0.95, seed 2026705036.

## Test results (30 questions)

| Method | Accuracy | Generated tokens | Model calls |
| --- | --- | --- | --- |
| Zero-shot | 11/30 (36.7%) | 9,647 | 30 |
| Four-shot | 8/30 (26.7%) | 5,309 | 30 |
| Self-consistency (4 samples) | 12/30 (40.0%) | 21,014 | 120 |
| Initial + reflection | 9/30 (30.0%) | 7,313 | 60 |
| Calculator agent v1 (final) | 7/30 (23.3%) | 2,953 | 38 |
| Calculator agent v2 (ablation) | 5/30 (16.7%) | 4,255 | 94 |

Runs: 8 December 2026, Google Colab, Tesla T4, PyTorch 2.14.1, Transformers 5.27.0. `a1_gsm8k.py` here differs from the run copies only in that the syntax hint in calculator error messages is applied to v2 alone, so it reproduces both runs: run 1 (all methods, v1 agent) had no hint, and run 2 ran only v2, with the hint.
