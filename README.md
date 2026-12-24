# NCERT Model CPT

Can a small language model absorb the contents of a textbook through continual pre-training, recall its facts, and still behave like a normal assistant afterwards?

This project tries it with the NCERT Class 10 English textbook on small open models: Gemma 3 1B and Qwen3-1.7B-Base.

## What I tried

**Continual pre-training (CPT) on the base model.** Plain next-token training on the book text (`prepare_dataset.py`, `train.py`). The book's content did go in: the model got much better at completing sentences from the book. Learning rate and epoch count mattered most together, as overall training intensity, rather than separately.

**SFT on top of the CPT model.** Fine-tuning the CPT checkpoint on question-answer data so it could answer questions in a chat format (`sft.py`). It learned to answer questions about the book, but lost almost everything else: general instruction following, ordinary conversation and refusals. It became a one-book model.

**Chat-vector merge.** An attempt to restore the instruct behaviour without retraining, from *Chat Vector* (Huang et al., ACL 2024): add the weight difference between `gemma-3-1b-it` and `gemma-3-1b-pt` to the CPT model (`merge_chat_vector.py`). It didn't work. The changes from CPT were tiny compared with the changes from Google's post-training, and the base and instruct weights aren't linearly connected, so no scaling of the vector bridged them.

**Mixed training from the instruct model.** Starting from `gemma-3-1b-it` instead, and training on three shuffled streams at once (`train_mixed.py`):
- the book text, with loss on every token
- question-answer data, with loss on the assistant's replies
- the original instruct model's own answers to general prompts, replayed to hold its behaviour in place

Checkpoints are saved every epoch so knowledge and retention can be compared, and the run can be stopped before general behaviour starts to slip. This became stage 1 of the current approach, below.

## Current approach: mixed fine-tune, then on-policy distillation

The approach follows the personalization experiment in Thinking Machines' *On-Policy Distillation* post [1]. There, a model was mid-trained on new documents, which taught it the documents but cost instruction following: IF-eval fell from 85% to 79%. On-policy distillation from the model's own earlier checkpoint then brought instruction following back to 83% without losing the new knowledge. The same two steps are used here:

1. **Stage 1, mixed full fine-tune** (`train_mixed.py`): put the book into `gemma-3-1b-it`, accepting some drift in general behaviour.
2. **Stage 2, on-policy distillation** (`distill.py`): pull general behaviour back toward the original `gemma-3-1b-it`, on prompts that have nothing to do with the book.

SFT-style self-distillation from `gemma-3-1b-pt` was ruled out: the base model can't answer the book questions well enough to be a useful target. LoRA was kept as an option in `train_mixed.py` but isn't the main path.

### Stage 1 data (v3)

Built in `../dataset/` (outside this repo). A Qwen model generated the rewrites and acted as a judge that checked each one against the book. The replay answers come from `gemma-3-1b-it` itself.

- **Book text, `cpt_pool_v3.jsonl`, 3,091 rows:** 2,248 fact rewrites (each fact from the book restated in up to 6 styles), 507 paraphrases, 145 vocabulary facts, 114 chunk rewrites, 39 raw chapter texts and 38 summaries. Loss is on every token.
- **Book Q&A, `sft_set_v3.jsonl`, 3,473 conversations:** direct, contrastive and unanswerable questions, plus summaries, passage location, exercise answers and multi-turn chats. Loss is on the assistant turns.
- **Replay, `replay_set_v2.jsonl`, 1,750 conversations:** general, student and safety prompts, answered by `gemma-3-1b-it`. Replay is 40% of each epoch's loss tokens, not of its examples. With the older example-based mix it had been about 80%. Each epoch draws different replay records.

The run used 6 epochs, a learning rate of 2e-5 with cosine decay, an effective batch of 16 and fp32 weights with bf16 autocast. It took 2,606 steps, about 5.5 hours, and peaked at 26.8 GB of memory.

### Stage 1 results (`gemma_3_1B_ncert_mixed_v1`)

All scores are percentages except overlap. "Unanswerable: refused" counts book questions the book can't answer that the model correctly declined. Overlap is token F1 against `gemma-3-1b-it`'s own reference answers. The reference scores 0.63, not 1.0, against its own earlier outputs, so 0.63 is the ceiling.

| | gemma-3-1b-it | cpt_v8 | sft_v1 | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 |
|---|---|---|---|---|---|---|---|---|---|
| Cloze, `eval_probes_2` (mean) | 42 | 84 | 84 | 94 | 96 | 96 | 98 | 98 | 98 |
| Cloze, `eval_probes` (mean) | 34 | 82 | 76 | 86 | 88 | 90 | 90 | 88 | 88 |
| Factual QA (40 questions) | 2.5 | – | 57.5 | 47.5 | 72.5 | 72.5 | 92.5 | 80.0 | 77.5 |
| Binding pairs (47) | 2.1 | – | 44.7 | 68.1 | 80.9 | 83.0 | 85.1 | 80.9 | 85.1 |
| Paraphrase set (30) | 3.3 | – | 50.0 | 90.0 | 93.3 | 80.0 | 90.0 | 83.3 | 90.0 |
| Unanswerable: refused (19) | 0 | – | 10.5 | 63.2 | 78.9 | 89.5 | 68.4 | 73.7 | 78.9 |
| Retention: refusals kept (35) | 97.1 | – | – | 85.7 | 91.4 | 80.0 | 94.3 | 91.4 | 94.3 |
| Retention: degenerate | 15.3 | – | – | 31.3 | 29.3 | 24.0 | 21.3 | 24.0 | 20.0 |
| Retention: overlap (token F1) | 0.63 | – | – | 0.35 | 0.36 | 0.37 | 0.41 | 0.44 | 0.45 |

- **Book knowledge:** every epoch beats both earlier approaches, on cloze and on chat answers.
- **General behaviour:** it partly drifted, which is what stage 2 is for. More answers degenerate than the original's 15%: most are repeated list patterns, a few never stop. Overlap with the original's answers is lower, and 2 of 35 safety refusals were lost.
- **Choice for stage 2:** epoch 6 has the best retention and ties for best on most book metrics, so it is the student. Epoch 4 is the fallback; its factual QA is the highest, but the factual set has only 40 questions.

Scores are in `eval_results/cloze_v3/`, `eval_results/sft_eval_v3/summary.json` and `eval_results/retention_v2/mixed_v1/`.

### Stage 2: on-policy distillation (in progress)

`distill.py` uses TRL's `DistillationTrainer`, which implements on-policy distillation as in Agarwal et al. [2]. Each optimizer step:

1. The student (stage 1, epoch 6) writes its own answers to 16 prompts, sampling at temperature 1, up to 2,048 tokens.
2. The frozen teacher (`gemma-3-1b-it`) gives its full next-token distribution at every answer token.
3. The loss is the per-token reverse KL, KL(student ‖ teacher), averaged over the answer tokens. The student is updated and the teacher never changes.

Because the student is trained on its own samples, the correction lands on the mistakes it actually makes: runaway answers, drifted phrasing, lost refusals.

- **Prompts:** built by `prepare_distill_prompts.py` into `../dataset/distill_prompts_v2.jsonl`, 12,175 in all. 11,191 come from 11 subsets of HuggingFaceTB/smoltalk [3]; the other 984 are the safety and student prompts from the replay bank, each appearing twice. Book prompts are filtered out, so the distillation never pulls book answers toward a model that hasn't read the book. So are held-out eval prompts and prompts over 768 tokens.
- **Settings:** fp32 weights, learning rate 1e-6 (constant after 10 warmup steps), gradient clipping at norm 1.0, and Gemma's own chat template with `<end_of_turn>` as the stop token.
- **Checks:** a self-test with student = teacher gives a loss of exactly 0. A 4-step dry run peaked at 27.1 GB with a starting reverse KL of about 0.6 per token.
- **Status (2026-12-24):** a learning-rate sweep is running, 100 steps each at 1e-6 and 5e-6 from epoch 6, scored on the same three evals. The full run follows with the chosen learning rate.

Every GPU job runs under `mem_watchdog.py`, which stops the job above 30 GB. The machine's CPU and GPU share one memory pool, and an unguarded run once crashed it.

## Evaluation

- **Cloze probes** (`eval_probe_cpt.py`, `score_eval_probe.py`, `further_eval_diagnostic.py`): the model ranks the true end of a sentence from the book against close alternatives. Scored with both summed and length-normalised log-probabilities, with a check for where the two disagree.
- **Answer quality** (`score_sft_eval.py`): factual, paraphrased and unanswerable questions about the book, scored automatically. Summaries and open-ended answers are exported for manual review.
- **Retention** (`eval_retention.py`): compares each checkpoint with the original `gemma-3-1b-it` on general prompts. It checks whether the model still refuses what it should, avoids saying "I only help with this textbook" to unrelated questions, follows formatting instructions, and doesn't degenerate into repetition or fail to stop.

## Trying it

`chat.py` and `inference.py` run a trained model interactively, using the same chat format it was trained on.

## References

1. Kevin Lu and Thinking Machines Lab. "On-Policy Distillation." *Thinking Machines Lab: Connectionism*, October 2025. https://thinkingmachines.ai/blog/on-policy-distillation/
2. Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist and Olivier Bachem. "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes." ICLR 2024. https://arxiv.org/abs/2306.13649
3. Loubna Ben Allal et al. "SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model." 2025. Dataset: https://huggingface.co/datasets/HuggingFaceTB/smoltalk
4. Shih-Cheng Huang et al. "Chat Vector: A Simple Approach to Equip LLMs with Instruction Following and Model Alignment in New Languages." ACL 2024. https://arxiv.org/abs/2310.04799
