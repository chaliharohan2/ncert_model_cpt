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

Checkpoints are saved every epoch so knowledge and retention can be compared, and the run can be stopped before general behaviour starts to slip.

## Evaluation

- **Cloze probes** (`eval_probe_cpt.py`, `score_eval_probe.py`, `further_eval_diagnostic.py`): the model ranks the true end of a sentence from the book against close alternatives. Scored with both summed and length-normalised log-probabilities, with a check for where the two disagree.
- **Answer quality** (`score_sft_eval.py`): factual, paraphrased and unanswerable questions about the book, scored automatically. Summaries and open-ended answers are exported for manual review.
- **Retention** (`eval_retention.py`): compares each checkpoint with the original `gemma-3-1b-it` on general prompts. It checks whether the model still refuses what it should, avoids saying "I only help with this textbook" to unrelated questions, follows formatting instructions, and doesn't degenerate into repetition or fail to stop.

## Trying it

`chat.py` and `inference.py` run a trained model interactively, using the same chat format it was trained on.
