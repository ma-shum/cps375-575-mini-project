# Tulu multitask SFT, 16,000 training examples

This is a separate **supervised fine-tuning** experiment for `Qwen/Qwen3.5-9B-Base` on Tinker. It does not run RL. The ZIP contains scripts, not downloaded dataset rows or trained weights. Run the builder to produce the dataset. All selected rows originate in `allenai/tulu-3-sft-mixture`, split `train`.

## Target composition

| Component | Train | Validation | Test |
|---|---:|---:|---:|
| Persona instruction following | 2,880 | 360 | 360 |
| No Robots | 2,240 | 280 | 280 |
| FLAN v2 | 1,280 | 160 | 160 |
| Persona math, algebra and grade-school math | 6,400 | 800 | 800 |
| Persona Python and Evol CodeAlpaca | 3,200 | 400 | 400 |
| **Total** | **16,000** | **2,000** | **2,000** |

The math/code rows are allocated by stable sampling within eligible source families, not a fixed quota for each individual math/code source. Actual source counts are recorded. The 40/40/20 general/math/code mix is a starting experiment, not an established optimum. Half of each math/code split must meet the harder-method heuristic. The builder fails if it cannot fill a quota; it never quietly repeats examples or substitutes benchmark data.

## Run in the course virtual environment

Extract this folder into your repository, alongside `evaluation/`. Commands below assume you start at the repository root. Keep the four Python files together. The bundled `run_tulu_only.py` is the previous script, unchanged; the new builder imports its benchmark loader, normalization, and general filters.

```bash
python -m pip install datasets==4.8.5
python -m unittest discover -s tulu_multitask_sft -p 'test_*.py' -v
python tulu_multitask_sft/build_tulu_multitask.py --directory data/tulu_multitask_16k --renderer role_colon
python tulu_multitask_sft/train_tulu_multitask.py --directory data/tulu_multitask_16k --dry-run
```

Use the course's remaining dependencies, including Tinker and tinker-cookbook. The full source scan and benchmark downloads require Hugging Face access and can take time. Source order does not determine selection: bounded hash-ranked candidate pools are built across the entire stream. If filtering exhausts a candidate pool, increase `--pool-factor 12` and rerun in a new output directory. More candidate rows use more RAM. Source changes or genuinely insufficient eligible data require review; increasing the pool cannot fix every shortage.

Optional `--ifeval-file`, `--math500-file`, and `--mbpp-file` flags accept the exact course JSONL benchmark exports. The original script also screens against the public MBPP splits. Downloads or reference-count failures stop preprocessing. `--revision COMMIT_SHA` pins the Tulu version; otherwise its resolved SHA is saved. The tokenizer SHA and benchmark revisions are recorded too.

## Formatting and preprocessing

* Preserve the previous one-user/one-assistant JSONL structure. Reject multi-turn, system/tool-turn, empty, or malformed conversations rather than discarding context to create an isolated answer.
* General rows retain the previous source selection and code/math/fence filters, with a 1,024-token maximum.
* Math keeps the existing worked solution. Explicit `ANSWER:`, `####`, the Persona final-answer phrase, or a terminal balanced `\\boxed{...}` supplies the final answer. Strip calculator annotations and append a last `ANSWER: ...` line. Never infer or solve a missing final answer. Drop ambiguous cases, math code/tool output, and obvious conflicting formatting requests. Review a sample for other prompt-format conflicts.
* Code keeps the original implementation, explanation, and fences. Do not append `ANSWER:` to code or instruction responses. Code answers are not executed by preprocessing and are not asserted to be functionally correct.
* Math/code examples allow up to **4,096 total rendered tokens**, including prompt, answer, and renderer overhead. This is an SFT sequence cap, distinct from the public evaluation's generation caps. Reject overlength examples; never truncate a solution. `--max-tokens` can change it. The trainer reads the same cap from the manifest and checks every example before passing it to `conversation_to_datum`.
* Screen both turns with the previous 13-word matching and benchmark-prompt trigram containment. Record rejected IDs/references, not benchmark training examples. Exact normalized prompts, IDs, long repeated answers, and high-Jaccard trigram prompt duplicates are removed before splitting. These checks detect lexical overlap, not every semantic paraphrase.
* Split selected unique examples deterministically at 80/10/10 within general-source and math/code hardness strata. Shuffle training examples together each epoch. JSONL rows contain only `messages`; provenance stays in the sidecar.

The harder-method rule requires at least 120 response words plus a method signal. Math signals include induction, case analysis, invariants, modular arithmetic, inequalities, combinatorics, recurrence, substitution and geometry. Code signals include dynamic programming, memoization, graph traversal, binary search, backtracking, heaps and complexity analysis. Long answers alone do not qualify. This preserves existing method demonstrations; it does not generate new reasoning, validate proofs, or certify difficulty. Short elegant hard solutions can be missed, and keyword mentions can produce false positives. Inspect a sample before spending the full training budget.

NuminaMath-TIR is excluded from this version because tool-dependent solutions do not fit the preserved plain single-pair format reliably. The math sources still include Persona MATH/algebra as well as easier math. No benchmark prompts are used for generating or rewriting examples.

## Train

Set `TINKER_API_KEY` privately in your terminal. Start with one epoch and use your team's agreed rank/batch/learning-rate settings for a controlled comparison. Example starting values:

```bash
python tulu_multitask_sft/train_tulu_multitask.py --directory data/tulu_multitask_16k --rank 32 --batch-size 8 --learning-rate 0.00001 --epochs 1 --publish
```

Omit `--publish` to save without publishing. Omit `--load-state` to retrain from the base model. Supplying a loadable training-state path continues its weights with a fresh optimizer. These are different experiments; record which you used. Checkpoint names, sampler paths and training-state paths are written to `sft_checkpoint.json`. Saved states support a later RL extension. Explicit `ttl_seconds=None` is passed when saving. No live training or publication has been performed by the assistant.

The trainer optimizes only `train.jsonl`, using assistant-message loss. It does not select checkpoints against validation or test: the default is a fixed one-epoch experiment. If you change settings based on validation, reserve the internal test split for a final comparison. Reusing rows from prior Tulu training can contaminate an internal holdout; check previous training manifests if continuing a previous checkpoint.

## Evaluate and retain evidence

From the repository root, substitute the saved sampler path:

```bash
python -m evaluation.eval_all --checkpoint_path 'tinker://YOUR_SAMPLER_PATH' --base_model Qwen/Qwen3.5-9B-Base --temperature 0.0 --top_p 1.0 --output_path evaluation/tulu_multitask_sft_results.json
```

Evaluate the existing Tulu-only SFT model with the same settings. Verify all 541 IFEval, 500 MATH-500 and 257 MBPP examples completed. Retain `train.jsonl`, `validation.jsonl`, `test.jsonl`, `split_ids.jsonl`, `excluded_overlap.json`, `summary.json`, and checkpoint receipts. Counts, hashes, total tokens, revisions, source counts and difficulty-proxy counts support reproducibility. This larger dataset and longer cap can cost substantially more than the earlier 8k/1024-token run; inspect dry-run token totals and current Tinker pricing before training.

## Verification and attribution

Seven dependency-free unit tests pass locally. A full Hugging Face build, live tokenizer compatibility check, Tinker training, and public evaluation have **not** run here. The data builder must complete successfully before this can be called a verified 20k-example dataset.

Source card: https://huggingface.co/datasets/allenai/tulu-3-sft-mixture

Reuse: previous `run_tulu_only.py` and its benchmark exclusion methods. New code: multitask sampling, method-biased selection, math normalization, longer nontruncating SFT training and tests. AI assistance: ChatGPT/Codex (GPT-6 per session identity), used for implementation, documentation and offline debugging. Record the session's visible model/version in your team's disclosure. These instructions document code usage; write the course report yourselves under the project policy. Tulu and its subsets have distinct licenses; retain source attribution and review the linked dataset card.
