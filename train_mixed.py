"""
Step 2: one training run that mixes all three streams, starting from an instruct model.

The previous path was CPT then SFT, in sequence, from the base model. It put the
knowledge in (cloze 44% -> 84%) but the finished model can do nothing except answer
questions about this one textbook: no instruction following, no conversation, no
refusals. The chat-vector merge was meant to hand those back and failed decisively
(|cpt-pt| = 41.5 against |it-pt| = 6749.7; pt and it are not linearly connected, so
no alpha and no merge method will bridge them).

So this script does the two jobs at once, from gemma-3-1b-it, with replay holding
the instruct behaviour in place:

  stream        loss on            purpose
  ------------  -----------------  --------------------------------------------
  cpt_pool_v3      every token        puts the book knowledge into the weights
  sft_set_v3       assistant turns    formats, multi-turn, "the book doesn't say"
  replay_set_v2    assistant turns    keeps the instruct behaviour you started with
                                      (gemma-3-1b-it's own answers, incl. safety)

All three are shuffled together within each epoch, so every batch contains some of
each. A batch made only of book text is a batch that pushes the instruct behaviour out.

Replay share is set in LOSS TOKENS (--replay-token-frac, default 40%), not examples:
a replay answer is ~1000 tokens and a book answer ~50, so a share by example count
put replay at ~80% of the gradient. Every epoch gets all the book data plus the next
slice of the replay pool, so replay records differ from epoch to epoch (6 epochs
need ~1840 records from the pool of 1750, so ~90 are seen twice). mix_manifest.json
in --out records which replay records went into which epoch.

How hard to train. The CPT sweeps found the knowledge landing best at a training
intensity (LR x epochs) of about 7.5e-4 - v8 was 5e-5 at that intensity. That
number is the one to keep in mind here, and it creates a real tension: a short,
gentle run (say 1.5e-5 x 3 epochs = 4.5e-5) is roughly a seventeenth of the
exposure that got cloze to 84%, and the book will not land. A run at the full
7.5e-4 is the one most likely to wear away the instruct behaviour. Replay is what
lets you push harder than you otherwise could, but nobody can tell you in advance
where this model's balance point is. So the defaults are one long run with a
checkpoint every epoch:

    --lr 2e-5 --epochs 6      (intensity 1.2e-4 by LR x epochs; but the v3 book data
                               gives each fact ~5 rewrites per epoch, so exposure per
                               fact per epoch is several times v8's)

and after EACH epoch you run the cloze scorer (knowledge - compare against v8's
84% and against gemma-3-1b-it's own cloze score, which is the real starting
point here, not the base model's 44%) and eval_retention.py (what you kept). You
want the last epoch before retention drops. If cloze is still climbing when
retention starts to fall, raise --cpt-repeat rather than the LR: it adds book
exposure without adding pressure on everything else. If cloze plateaus well below
v8 with retention intact, the next run is --lr 5e-5.

Usage
  # full fine-tune, the default path
  python train_mixed.py                       # 2e-5, 6 epochs, save every epoch

  # LoRA instead - much cheaper, forgets less, learns less, and wants a higher LR.
  # This is also how you test the per-subject-adapter idea: one adapter per subject
  # over one base model.
  python train_mixed.py --lora --lr 2e-4 --epochs 6

  # sanity pass: build the data, print the loss masks, train on 50 steps, stop
  python train_mixed.py --dry-run

  # always run it under the memory watchdog: memory is shared with vLLM on this machine
  python mem_watchdog.py --limit-gb 30 --log run_mem.txt -- python train_mixed.py
"""
import argparse
import gc
import json
import os
import random

# Less fragmentation in the CUDA allocator; must be set before torch touches CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainerCallback, TrainingArguments)

ROOT = "/home/nz-dgx-spark-01/Documents/Nyalazone/ncert_model_content_training"
DEFAULTS = dict(
    model=f"google/gemma-3-1b-it",
    cpt=f"{ROOT}/dataset/cpt_pool_v3.jsonl",
    sft=f"{ROOT}/dataset/sft_set_v3.jsonl",
    replay=f"{ROOT}/dataset/replay_set_v2.jsonl",
    out=f"{ROOT}/ncert_model_mixed/models/gemma_3_1B_ncert_mixed_v1",
)

# The same template as sft.py, plus system messages. {% generation %} is what makes
# return_assistant_tokens_mask work; Gemma's stock template has no such marker, so
# without this the assistant mask comes back empty and nothing is trained.
# A system message is handled the way Gemma's own template does it: no turn of its
# own, its text goes in front of the first user message followed by a blank line.
# (Without this branch it was silently dropped.)
# The trailing newline is emitted as output because Jinja's trim_blocks deletes a
# literal newline written straight after a block tag - which is invisible in
# single-turn data and wrong in every multi-turn conversation.
CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% if messages[0]['role'] == 'system' %}"
    "{% set first_user_prefix = messages[0]['content'] + '\\n\\n' %}"
    "{% set loop_messages = messages[1:] %}"
    "{% else %}"
    "{% set first_user_prefix = '' %}"
    "{% set loop_messages = messages %}"
    "{% endif %}"
    "{% for message in loop_messages %}"
    "{% if message['role'] == 'user' %}"
    "<start_of_turn>user\n{{ first_user_prefix if loop.first else '' }}"
    "{{ message['content'] | trim }}<end_of_turn>\n"
    "{% elif message['role'] == 'assistant' %}"
    "<start_of_turn>model\n"
    "{% generation %}{{ message['content'] | trim }}<end_of_turn>{% endgeneration %}"
    "{{ '\\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)

# Conversations the template must render byte-identically to the model's own.
TEMPLATE_PROBES = [
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."},
     {"role": "user", "content": "And again?"}],
    [{"role": "system", "content": "Be brief. "}, {"role": "user", "content": " Hi "},
     {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "And again?"}],
]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
class MixedDataset(TorchDataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def build_cpt_examples(tok, path, block, text_key=None, exclude_types=()):
    """Raw book text -> fixed-length windows, loss on every token.

    Each document gets its own BOS and is windowed separately rather than packed
    across documents, so no window straddles two chapters. add_special_tokens=False
    because the BOS is added explicitly - Gemma's tokenizer would otherwise add a
    second one and the model would see a BOS it never sees at inference.

    Rows whose "type" is in exclude_types are left out. qa_plain ('Q: .. A: ..' text)
    is excluded by default: with loss on every token it teaches the model to keep
    going with more invented Q/A pairs. Its content is in the chat stream instead.
    """
    rows = load_jsonl(path)
    if exclude_types:
        n0 = len(rows)
        rows = [r for r in rows if r.get("type") not in exclude_types]
        if len(rows) < n0:
            print(f"  {path}: left out {n0 - len(rows)} rows of type {sorted(exclude_types)}")
    if text_key is None:
        for k in ("text", "raw_text", "content", "chunk"):
            if k in rows[0]:
                text_key = k
                break
        else:
            raise SystemExit(f"no text field in {path}; columns are {list(rows[0])}. "
                             f"Pass --cpt-text-key.")
    bos = tok.bos_token_id
    out, n_tok = [], 0
    for r in rows:
        ids = [bos] + tok(r[text_key], add_special_tokens=False)["input_ids"]
        n_tok += len(ids)
        windows = [ids[s:s + block] for s in range(0, len(ids), block)]
        # A short trailing stub is merged back into the window before it rather than
        # dropped. Dropping would quietly leave the last sentences of a chunk out of
        # training, and coverage is the whole point of this stream.
        if len(windows) > 1 and len(windows[-1]) < 32:
            windows[-2] = windows[-2] + windows.pop()
        for w in windows:
            out.append({"input_ids": w, "labels": list(w), "stream": "cpt"})
    print(f"  {path}: {len(rows)} documents, {n_tok:,} tokens -> {len(out)} windows "
          f"(field {text_key!r}); every token is covered exactly once")
    return out


def build_chat_examples(tok, path, stream, max_length):
    """Chat records -> templated ids with loss on the assistant turns only."""
    rows = load_jsonl(path)
    out, dropped = [], 0
    for r in rows:
        enc = tok.apply_chat_template(r["messages"], tokenize=True, return_dict=True,
                                      return_assistant_tokens_mask=True)
        ids, mask = enc["input_ids"], enc["assistant_masks"]
        if len(ids) > max_length:
            dropped += 1
            continue
        if sum(mask) == 0:
            raise SystemExit(f"{r.get('id')}: empty assistant mask - the chat template "
                             f"lost its {{% generation %}} markers")
        out.append({"input_ids": ids,
                    "labels": [t if m else -100 for t, m in zip(ids, mask)],
                    "stream": stream,
                    "id": r.get("id"),
                    "tag": r.get("tag") or r.get("type")})
    if dropped:
        print(f"  {path}: dropped {dropped} records longer than {max_length} tokens")
    return out


class Collator:
    """Pads right, pads labels with -100.

    Labels are NOT shifted here. The model shifts internally, so labels line up with
    input_ids position for position - the same convention DataCollatorForLanguageModeling
    uses.
    """

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids, labels, attn = [], [], []
        for b in batch:
            k = n - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * k)
            labels.append(b["labels"] + [-100] * k)
            attn.append([1] * len(b["input_ids"]) + [0] * k)
        return {"input_ids": torch.tensor(ids),
                "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}


def loss_tokens(ex):
    return sum(1 for l in ex["labels"] if l != -100)


def build_epochs(book, replay_pool, epochs, replay_token_frac, eff_batch):
    """One shuffled example list per epoch: all the book examples, plus replay records
    worth replay_token_frac of that epoch's loss tokens.

    Replay is measured in loss tokens, not examples. gemma's replay answers run to
    ~1000 tokens against ~50 for a book answer, so a share by example count puts
    replay at ~80% of the gradient.

    Each epoch takes the NEXT records from one shuffled pass over the replay pool, so
    replay is not the same records repeated every epoch. Records only come round
    again once the whole pool has been used, and that is reported.

    Every epoch is topped up with replay to a multiple of eff_batch, so epoch
    boundaries fall on optimizer steps and each epoch can be saved exactly.
    """
    book_tok = sum(loss_tokens(e) for e in book)
    budget = book_tok * replay_token_frac / (1 - replay_token_frac)
    order = list(range(len(replay_pool)))
    random.shuffle(order)
    pos, wraps = 0, 0
    epoch_lists, stats = [], []
    for ep in range(epochs):
        taken, tok_sum = [], 0
        while tok_sum < budget or (len(book) + len(taken)) % eff_batch:
            if len(taken) == len(replay_pool):
                raise SystemExit(
                    f"replay pool too small: one epoch needs more than all {len(replay_pool)} "
                    f"records to reach {replay_token_frac:.0%} of loss tokens. Lower "
                    f"--replay-token-frac or generate more with build_replay_set.py.")
            if pos == len(order):
                random.shuffle(order)
                pos, wraps = 0, wraps + 1
            r = replay_pool[order[pos]]
            pos += 1
            taken.append(r)
            tok_sum += loss_tokens(r)
        ex = book + taken
        random.shuffle(ex)
        epoch_lists.append(ex)
        stats.append({"epoch": ep + 1, "examples": len(ex), "replay_records": len(taken),
                      "replay_tokens": tok_sum, "book_tokens": book_tok,
                      "replay_share": tok_sum / (tok_sum + book_tok),
                      "replay_ids": [r["id"] for r in taken]})
    used = min(len(replay_pool), sum(s["replay_records"] for s in stats))
    if wraps:
        print(f"note: {epochs} epochs went round the replay pool {wraps + pos / len(order):.2f} "
              f"times, so some replay records are seen more than once.")
    else:
        print(f"replay: {used} of {len(replay_pool)} pool records used, none repeated")
    return epoch_lists, stats


class SaveAtEpochEnds(TrainerCallback):
    """Saves a checkpoint at the given optimizer steps (our epoch boundaries). The
    Trainer runs a single pass over all epochs, so its own save_strategy="epoch"
    would save only once, at the end."""

    def __init__(self, steps):
        self.steps = set(steps)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            control.should_save = True
            # Saving copies the fp32 weights (~4 GB) into CPU memory, which on this
            # machine is the same pool as the GPU's. Hand back the allocator's cached
            # activation memory first, so the save does not raise the run's peak.
            torch.cuda.empty_cache()
        return control

    def on_save(self, args, state, control, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        return control


def show(tok, ex, title):
    ids, labels = ex["input_ids"], ex["labels"]
    trained = tok.decode([t for t, l in zip(ids, labels) if l != -100])
    print(f"--- {title} ({len(ids)} tokens, {sum(1 for l in labels if l != -100)} carry loss)")
    print("    full   :", repr(tok.decode(ids)[:260]))
    print("    trained:", repr(trained[:260]))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    # starting model: the instruction-tuned gemma, so chat behaviour is there from step 0
    ap.add_argument("--model", default=DEFAULTS["model"])
    # book text (raw chapters, paraphrases, fact rewrites...): plain next-token loss on every token
    ap.add_argument("--cpt", default=DEFAULTS["cpt"])
    # book Q&A conversations: loss on the assistant turns only
    ap.add_argument("--sft", default=DEFAULTS["sft"])
    # general conversations answered by gemma-3-1b-it itself, so training on them
    # rehearses the original behaviour instead of teaching a new one
    ap.add_argument("--replay", default=DEFAULTS["replay"])
    ap.add_argument("--out", default=DEFAULTS["out"])
    # field holding the text in cpt rows (None = guess from the usual names)
    ap.add_argument("--cpt-text-key", default=None)

    # peak learning rate for AdamW, reached after warmup, then cosine-decayed to 0
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=6,
                    help="the v3 book data is ~3x v2's and every fact has ~5 rewrites, so each "
                         "epoch gives far more exposure per fact than v8's did")
    # batch 1 x 16: the same effective batch as 2 x 8, but the full-vocabulary logits
    # (262k x 2094 tokens, fp32) are only built for one sequence at a time. With 2 x 8
    # the run does not fit a 30 GB memory limit.
    ap.add_argument("--batch-size", type=int, default=1)
    # forward/backward passes summed into one optimizer step: effective batch = 1 x 16
    ap.add_argument("--grad-accum", type=int, default=16)
    # book text is cut into windows of this many tokens; each window is one example
    ap.add_argument("--block", type=int, default=1024, help="CPT window length")
    ap.add_argument("--max-length", type=int, default=4096,
                    help="records longer than this are dropped. build_replay_set.py prints the "
                         "longest replay record; keep this above it")
    # seeds the epoch shuffles and the replay draw, so a run can be reproduced exactly
    ap.add_argument("--seed", type=int, default=64)

    ap.add_argument("--replay-token-frac", type=float, default=0.40,
                    help="replay as a share of each epoch's LOSS TOKENS (not examples). "
                         "Each epoch draws different replay records from the pool.")
    ap.add_argument("--cpt-repeat", type=float, default=1.0,
                    help="how many times the raw-text windows are repeated per epoch. "
                         "Raise it if the book knowledge is not landing.")
    ap.add_argument("--cpt-exclude-types", default="qa_plain",
                    help="comma-separated cpt_pool row types to leave out of the raw-text "
                         "stream ('' for none)")

    # LoRA instead of a full fine-tune (not the main path; kept for comparison):
    # train small low-rank adapters and freeze the base weights
    ap.add_argument("--lora", action="store_true")
    # adapter rank: each adapted matrix gets an r-dimensional update (capacity)
    ap.add_argument("--lora-r", type=int, default=32)
    # adapter update is scaled by alpha / r (here 2x)
    ap.add_argument("--lora-alpha", type=int, default=64)
    # dropout on the adapter input during training
    ap.add_argument("--lora-dropout", type=float, default=0.05)

    ap.add_argument("--cuda-mem-cap-gb", type=float, default=26,
                    help="hard cap on this process's CUDA memory: going over raises an OOM "
                         "error instead of taking the machine down (memory is shared with "
                         "vLLM). Run under mem_watchdog.py too, which also counts RSS.")
    ap.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True,
                    help="recompute activations in the backward pass: less memory, slower. "
                         "Needed to stay under 30 GB (measured peak 26.1 GB with it)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the data, print the masks, run 50 steps, stop")
    a = ap.parse_args()

    assert os.path.abspath(a.out) != os.path.abspath(a.model), \
        "--out must differ from --model, or the starting model is overwritten"
    for p in (a.cpt, a.sft, a.replay):
        if not os.path.exists(p):
            raise SystemExit(f"missing input: {p}")
    if not a.dry_run and os.path.isdir(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} already has files in it. Pick a new --out (e.g. _v2); "
                         f"earlier checkpoints are never overwritten.")
    if not 0 < a.replay_token_frac < 1:
        raise SystemExit("--replay-token-frac must be between 0 and 1")

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.cuda_mem_cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.cuda_mem_cap_gb * 1024 ** 3 / total))
        print(f"CUDA memory capped at {a.cuda_mem_cap_gb} GB")

    tok = AutoTokenizer.from_pretrained(a.model)

    # The starting model has its own template. Ours differs only by the generation
    # markers, so the rendered text must be byte-identical - otherwise training
    # teaches a format the model was never instruct-tuned on.
    if tok.chat_template:
        for probe in TEMPLATE_PROBES:
            theirs = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
            ours = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True,
                                           chat_template=CHAT_TEMPLATE)
            if theirs != ours:
                print("!! the training template does not render the same text as the model's own:")
                print("   model's:", repr(theirs))
                print("   ours   :", repr(ours))
                raise SystemExit("fix the template before training")
        print(f"template check: renders identically to the model's own template "
              f"({len(TEMPLATE_PROBES)} probes, with and without a system message)")
    tok.chat_template = CHAT_TEMPLATE
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print("\nbuilding data ...")
    excl = {t for t in a.cpt_exclude_types.split(",") if t}
    cpt = build_cpt_examples(tok, a.cpt, a.block, a.cpt_text_key, excl)
    if a.cpt_repeat != 1.0:
        k = int(len(cpt) * a.cpt_repeat)
        cpt = (cpt * (int(a.cpt_repeat) + 1))[:k]
    sft = build_chat_examples(tok, a.sft, "sft", a.max_length)
    replay_pool = build_chat_examples(tok, a.replay, "replay", a.max_length)

    eff_batch = a.batch_size * a.grad_accum
    epoch_lists, stats = build_epochs(cpt + sft, replay_pool, a.epochs,
                                      a.replay_token_frac, eff_batch)
    examples = [e for ep in epoch_lists for e in ep]
    if a.dry_run:
        # Put the longest examples first, so the dry run hits the worst-case memory
        # within its 50 steps instead of whenever they come up in the shuffle.
        longest = sorted(range(len(examples)), key=lambda i: -len(examples[i]["input_ids"]))
        head = set(longest[:2 * eff_batch])
        examples = [examples[i] for i in longest[:2 * eff_batch]] + \
                   [e for i, e in enumerate(examples) if i not in head]
        print(f"dry run: longest {2 * eff_batch} examples first "
              f"({len(examples[0]['input_ids'])} tokens max)")
    # The epoch boundaries, in optimizer steps. Each epoch is a multiple of eff_batch.
    epoch_end_steps = []
    for ep in epoch_lists:
        epoch_end_steps.append((epoch_end_steps[-1] if epoch_end_steps else 0)
                               + len(ep) // eff_batch)

    first = epoch_lists[0]
    tokens = {}
    for e in first:
        tokens[e["stream"]] = tokens.get(e["stream"], 0) + loss_tokens(e)
    total_tok = sum(tokens.values())
    print(f"\nper epoch ({a.epochs} epochs, each with different replay records)")
    print(f"{'stream':10s} {'examples':>9s} {'loss tokens':>13s} {'share':>7s}")
    for s in ("cpt", "sft", "replay"):
        n = sum(1 for e in first if e["stream"] == s)
        print(f"{s:10s} {n:9d} {tokens.get(s, 0):13,d} {tokens.get(s, 0) / total_tok:6.1%}")
    print(f"{'total':10s} {len(first):9d} {total_tok:13,d}")
    print("replay share by epoch: "
          + "  ".join(f"{s['epoch']}:{s['replay_share']:.1%}" for s in stats))
    print(f"optimizer steps: {epoch_end_steps[-1]} in all, epochs end at {epoch_end_steps}")

    for s in ("cpt", "sft", "replay"):
        ex = next(e for e in first if e["stream"] == s)
        show(tok, ex, s)
    print()

    # fp32 master weights, with bf16=True autocasting forward(). The dtype must be
    # given: transformers 5 loads in the checkpoint's own dtype (bf16 for gemma-3), and
    # pure-bf16 weights round away most updates at a 2e-5 learning rate.
    # Loaded straight onto the GPU: a CPU copy first would add ~4 GB of RSS, and on this
    # machine CPU and GPU memory are the same pool.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, device_map="cuda")
    assert next(model.parameters()).dtype == torch.float32
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    model.generation_config.eos_token_id = [tok.eos_token_id, eot]

    if a.lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
            bias="none", task_type="CAUSAL_LM",
            # MLP modules included on purpose: knowledge injection needs them, and
            # attention-only LoRA is the usual reason a LoRA "won't learn facts".
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()

    # All epochs are laid out in advance (each with its own replay records) and
    # trained as ONE sequential pass, so the Trainer sees num_train_epochs=1. The
    # cosine schedule therefore spans the whole run, exactly as it did with
    # num_train_epochs=N, and a checkpoint is saved at each epoch boundary.
    args = TrainingArguments(
        output_dir=a.out,               # checkpoints and trainer state
        learning_rate=a.lr,             # peak LR (see --lr)
        num_train_epochs=1,             # one pass over the pre-built list, which already holds
                                        # all --epochs epochs (see the comment above)
        max_steps=50 if a.dry_run else -1,   # -1 = the whole list
        per_device_train_batch_size=a.batch_size,   # sequences per forward/backward pass
        gradient_accumulation_steps=a.grad_accum,   # passes per optimizer step
        train_sampling_strategy="sequential",   # the epoch lists are already shuffled
        lr_scheduler_type="cosine",     # LR follows half a cosine from the peak down to 0
                                        # over the run: big steps early, small at the end
        warmup_steps=0.03,              # LR ramps up over the first 3% of steps. A float < 1 is
                                        # a ratio of total steps (transformers 5 removed
                                        # warmup_ratio)
        logging_steps=10,               # print loss / grad norm / LR every 10 optimizer steps
        save_strategy="no",             # saving is done by SaveAtEpochEnds below
        save_total_limit=None,          # keep every epoch: you need to score each one
        save_only_model=True,           # weights only: ~4 GB per epoch instead of ~12 GB
                                        # with optimizer state (so no resuming mid-run)
        bf16=True,                      # bf16 mixed precision: accelerate wraps the model's
                                        # forward() in bf16 autocast, so matmuls run in bf16,
                                        # while weights, grads and AdamW state stay fp32
                                        # (verified on a tiny Gemma, 2026-12-24)
        gradient_checkpointing=a.grad_checkpointing,   # keep only each layer's input in
                                        # the forward pass and recompute the rest during the
                                        # backward: ~30% more compute, far less memory
        seed=a.seed,                    # Trainer's own RNG (dropout etc.)
        report_to="none",               # no wandb/tensorboard
        remove_unused_columns=False,    # "stream"/"tag"/"id" are ours, not the model's
    )

    callbacks = []
    if not a.dry_run:
        os.makedirs(a.out, exist_ok=True)
        # What went into each epoch, so the run can be reproduced and every
        # checkpoint traced back to its replay records.
        with open(os.path.join(a.out, "mix_manifest.json"), "w") as f:
            json.dump({"args": vars(a), "eff_batch": eff_batch,
                       "epoch_end_steps": epoch_end_steps,
                       "checkpoints": {f"epoch_{i + 1}": f"checkpoint-{s}"
                                       for i, s in enumerate(epoch_end_steps)},
                       "epochs": stats}, f, indent=1)
        callbacks.append(SaveAtEpochEnds(epoch_end_steps))

    trainer = Trainer(model=model, args=args, train_dataset=MixedDataset(examples),
                      data_collator=Collator(tok.pad_token_id), callbacks=callbacks)
    trainer.train()
    print(f"CUDA peak: {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB allocated, "
          f"{torch.cuda.max_memory_reserved() / 1024 ** 3:.1f} GB reserved")

    if a.dry_run:
        print("\ndry run finished - nothing saved.")
        return

    trainer.save_model(a.out)
    tok.save_pretrained(a.out)          # persists the chat template for inference
    for i, s in enumerate(epoch_end_steps):
        ck = os.path.join(a.out, f"checkpoint-{s}")
        if os.path.isdir(ck):
            tok.save_pretrained(ck)     # each checkpoint must carry the same template
            link = os.path.join(a.out, f"epoch_{i + 1}")
            if not os.path.exists(link):
                os.symlink(f"checkpoint-{s}", link)
    print(f"\nsaved to {a.out}  (epoch_1 .. epoch_{a.epochs} point at the checkpoints)")
    print("Now score EVERY epoch checkpoint:")
    print(f"  python score_eval_probe.py  <checkpoint>         # cloze: did the book land")
    print(f"  python eval_retention.py --model <checkpoint>    # what you kept")
    print(f"  python score_sft_eval.py  --models <name>        # chat answers (add it to MODELS)")
    print("Pick checkpoints on both knowledge and retention; distillation comes next.")


if __name__ == "__main__":
    main()