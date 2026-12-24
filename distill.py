"""
Stage 2: on-policy distillation from the original google/gemma-3-1b-it.

Stage 1 (train_mixed.py) put the book into the model but drifted its general
behaviour away from gemma-3-1b-it: more runaway answers, lower overlap with the
original's outputs, and a few lost refusals. This stage pulls general behaviour back
toward the original without touching the book.

How one optimizer step works
  1. Take --grad-accum prompts (16) from distill_prompts_v2.jsonl. None of them are
     about the book; see prepare_distill_prompts.py.
  2. The STUDENT (the stage-1 checkpoint) writes its own answer to each, sampling at
     temperature 1, up to --max-completion-tokens. This is the "on-policy" part: it is
     trained on its own outputs, the mistakes it actually makes, not on someone
     else's answers.
  3. The TEACHER (frozen gemma-3-1b-it) reads the same prompt + student answer and
     gives, at every position, its full next-token distribution over the vocabulary.
  4. Loss = reverse KL(student || teacher) per answer token, averaged over all answer
     tokens in the step. Reverse KL is mode-seeking: it pushes down tokens the student
     likes and the teacher does not, which is what fixes runaway and drifting answers.
  5. One AdamW update of the student. The teacher never changes.

Why this should keep the book: the loss is only computed on non-book prompts, and
at a learning rate 20x lower than stage 1. The book knowledge sits in weights this
objective has no reason to move, though it can still erode, so every checkpoint is
scored on the book evals again.

The trainer is TRL's DistillationTrainer (trl 1.13), with three changes made here:
  - Stop token. Gemma's tokenizer has eos = <eos>, but a chat turn ends with
    <end_of_turn>. TRL stops generation, and masks the loss, at the tokenizer's eos,
    so the student would run past the end of its turn and be trained on that text.
    The tokenizer used here has eos set to <end_of_turn>.
  - Generation runs under bf16 autocast, the same precision as the training forward
    pass, so sampling is faster and the answers come from the same model the loss sees.
  - Sample completions are written to completions.jsonl in --out instead of being
    printed as rich tables.

Both models are loaded in fp32 (like train_mixed.py). The prompt is rendered with
Gemma's own chat template; the stage-1 checkpoint renders identically, and that is
checked at startup.

Memory: student weights + grads + AdamW (16 GB) + teacher (4 GB) + activations. Run
under the watchdog:

  python mem_watchdog.py --limit-gb 30 -- python distill.py --selftest   # student = teacher; loss must be ~0
  python mem_watchdog.py --limit-gb 30 -- python distill.py --dry-run    # 4 steps, scratch dir, timing + memory
  python mem_watchdog.py --limit-gb 30 -- python distill.py              # full run (ask first)

Then score every checkpoint (cloze, score_sft_eval, eval_retention) like stage 1.
"""
import argparse
import gc
import json
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import trl
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DistillationConfig, DistillationTrainer

ROOT = "/home/nz-dgx-spark-01/Documents/Nyalazone/ncert_model_content_training"
TEACHER = "google/gemma-3-1b-it"
STUDENT = f"{ROOT}/ncert_model_mixed/models/gemma_3_1B_ncert_mixed_v1/epoch_6"

TEMPLATE_PROBES = [
    [{"role": "user", "content": "What is a noun?"}],
    [{"role": "system", "content": "Be brief."},
     {"role": "user", "content": "Hi"},
     {"role": "assistant", "content": "Hello!"},
     {"role": "user", "content": "Name a colour."}],
]


class Distiller(DistillationTrainer):
    """DistillationTrainer with bf16 sampling and completions logged to a jsonl file."""

    def __init__(self, *args, gen_autocast=True, completions_path=None, **kw):
        super().__init__(*args, **kw)
        self.gen_autocast = gen_autocast
        self.completions_path = completions_path

    def _generate_single_turn(self, *args, **kw):
        if not self.gen_autocast:
            return super()._generate_single_turn(*args, **kw)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super()._generate_single_turn(*args, **kw)

    def log(self, logs, start_time=None):
        # let the parent average and log the metrics, but not print rich tables
        keep, self.log_completions = self.log_completions, False
        try:
            super().log(logs, start_time)
        finally:
            self.log_completions = keep
        if self.completions_path and self.model.training and self._logs["prompt"]:
            with open(self.completions_path, "a") as f:
                for p, c in list(zip(self._logs["prompt"], self._logs["completion"]))[:4]:
                    f.write(json.dumps({"step": self.state.global_step, "prompt": p[-600:],
                                        "completion": c}, ensure_ascii=False) + "\n")


class FreeMemoryAroundSaves(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if control.should_save:
            gc.collect()
            torch.cuda.empty_cache()

    def on_save(self, args, state, control, **kw):
        gc.collect()
        torch.cuda.empty_cache()


def load_prompts(path, dry_run, n_dry, tok):
    rows = [json.loads(l) for l in open(path)]
    if dry_run:
        # longest prompts first, so the dry run sees the worst-case memory
        rows.sort(key=lambda r: -len(tok.apply_chat_template(
            r["prompt"], add_generation_prompt=True, tokenize=True)["input_ids"]))
        rows = rows[:n_dry]
    return Dataset.from_list([{"prompt": r["prompt"]} for r in rows]), len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=STUDENT)
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--prompts", default=f"{ROOT}/dataset/distill_prompts_v2.jsonl")
    ap.add_argument("--out", default=f"{ROOT}/ncert_model_distill/models/gemma_3_1B_ncert_distill_v1")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--lr-scheduler", default="constant_with_warmup",
                    help="constant after warmup, so checkpoints along the run differ only in "
                         "how long they trained")
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--grad-accum", type=int, default=16, help="prompts per optimizer step")
    ap.add_argument("--max-steps", type=int, default=-1, help="-1 = one pass over the prompts")
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--max-completion-tokens", type=int, default=2048,
                    help="matches the replay set and eval_retention, so normal long answers "
                         "finish and the student is trained on how they end")
    ap.add_argument("--beta", type=float, default=1.0, help="1.0 = reverse KL, 0.0 = forward KL")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--cuda-mem-cap-gb", type=float, default=26)
    ap.add_argument("--gen-autocast", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="4 steps on the longest prompts, scratch dir")
    ap.add_argument("--selftest", action="store_true",
                    help="student = teacher, 2 steps: the loss must be ~0, or the pipeline is wrong")
    a = ap.parse_args()

    if a.selftest:
        a.student, a.dry_run, a.lr = a.teacher, True, 0.0   # lr 0: both steps compare identical models
    if a.dry_run:
        job_tmp = os.environ.get("CLAUDE_JOB_DIR", ROOT + "/scripts/v3")
        a.out = os.path.join(job_tmp, "tmp", "distill_selftest" if a.selftest else "distill_dry")
        a.max_steps = 2 if a.selftest else 4
        a.save_steps = 2
    elif os.path.isdir(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} is not empty; pick a new --out (never overwrite a checkpoint)")
    os.makedirs(a.out, exist_ok=True)

    if torch.cuda.is_available() and a.cuda_mem_cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.cuda_mem_cap_gb * 2**30 / total))

    # --- tokenizer: Gemma's own, with <end_of_turn> as the stop token ---
    tok = AutoTokenizer.from_pretrained(a.teacher, padding_side="left")
    tok.eos_token = "<end_of_turn>"
    assert tok.eos_token_id == 106 and tok.pad_token_id == 0, (tok.eos_token_id, tok.pad_token_id)
    student_tok = AutoTokenizer.from_pretrained(a.student)
    for conv in TEMPLATE_PROBES:
        ours = student_tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        gemma = tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        assert ours == gemma, f"student template renders differently:\n{ours!r}\n{gemma!r}"
    print("template check: student checkpoint and Gemma render prompts identically")

    n_dry = a.grad_accum * a.max_steps if a.dry_run else 0
    ds, n_prompts = load_prompts(a.prompts, a.dry_run, n_dry, tok)
    steps = a.max_steps if a.max_steps > 0 else n_prompts // a.grad_accum
    print(f"{n_prompts} prompts, {a.grad_accum} per step -> {steps} steps")

    # --- models, fp32 ---
    student = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.float32, device_map="cuda")
    teacher = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.float32, device_map="cuda")
    teacher.eval().requires_grad_(False)
    assert next(student.parameters()).dtype == torch.float32

    cfg = DistillationConfig(
        output_dir=a.out,
        learning_rate=a.lr,
        lr_scheduler_type=a.lr_scheduler,
        warmup_steps=a.warmup_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=1,
        max_steps=a.max_steps,
        max_completion_length=a.max_completion_tokens,
        temperature=a.temperature,
        top_p=1.0,
        top_k=0,
        beta=a.beta,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=a.save_steps,
        save_only_model=True,
        log_completions=True,
        report_to="none",
        seed=a.seed,
        shuffle_dataset=not a.dry_run,
        weight_decay=0.0,
        max_grad_norm=1.0,
    )
    trainer = Distiller(
        model=student,
        teacher_model=teacher,
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        callbacks=[FreeMemoryAroundSaves()],
        gen_autocast=a.gen_autocast,
        completions_path=os.path.join(a.out, "completions.jsonl"),
    )

    manifest = {"args": vars(a), "n_prompts": n_prompts, "steps": steps,
                "trl": trl.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(manifest, open(os.path.join(a.out, "distill_manifest.json"), "w"), indent=2)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    dt = time.time() - t0
    print(f"\n{steps} steps in {dt / 60:.1f} min ({dt / max(1, steps):.0f} s/step)")
    print(f"CUDA peak: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GB reserved")

    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    if a.selftest:
        print(f"selftest losses (student = teacher): {losses}")
        assert max(losses) < 1e-3, "student = teacher should give ~0 loss; the pipeline is wrong"
        print("SELFTEST PASSED")

    # checkpoints keep the stage-1 tokenizer and chat template, as train_mixed's do
    for d in sorted(os.listdir(a.out)):
        if d.startswith("checkpoint-"):
            student_tok.save_pretrained(os.path.join(a.out, d))
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["log_history"] = trainer.state.log_history
    json.dump(manifest, open(os.path.join(a.out, "distill_manifest.json"), "w"), indent=2)
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()
