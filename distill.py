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

The trainer is TRL's DistillationTrainer (trl 1.13), with two changes made here:
  - Stop token. Gemma's tokenizer has eos = <eos>, but a chat turn ends with
    <end_of_turn>. TRL stops generation, and masks the loss, at the tokenizer's eos,
    so the student would run past the end of its turn and be trained on that text.
    The tokenizer used here has eos set to <end_of_turn>.
  - Sample completions are written to completions.jsonl in --out instead of being
    printed as rich tables.

Precision (measured on a tiny Gemma, 2026-12-24). Both models hold fp32 weights,
like train_mixed.py. bf16=True makes accelerate wrap the model's forward() in bf16
autocast, so generation (which calls forward) runs in bf16. TRL's loss does not call
forward(): to avoid building the full 262k-vocab logits it runs the backbone
directly and projects to the vocabulary in chunks, which bypasses that wrapper. So
the student and teacher passes that compute the loss run in fp32: exact, but slower
than bf16. An earlier version also wrapped generation in autocast; that was a no-op
and was removed.

The prompt is rendered with Gemma's own chat template; the stage-1 checkpoint
renders identically, and that is checked at startup.

Memory: student weights + grads + AdamW (16 GB) + teacher (4 GB) + activations. Run
under the watchdog:

  python mem_watchdog.py --limit-gb 30 -- python distill.py --selftest   # student = teacher; loss must be ~0
  python mem_watchdog.py --limit-gb 30 -- python distill.py --dry-run    # 4 steps, scratch dir, timing + memory
  python mem_watchdog.py --limit-gb 30 -- python distill.py              # full run (ask first)
  python mem_watchdog.py --limit-gb 30 -- python distill.py --resume     # continue a stopped run

Stopping and resuming. Every checkpoint holds the full training state: weights,
AdamW moments, LR scheduler, RNG states and trainer state (save_only_model=False,
~12 GB each). A marker file, COMPLETE, is written only after all of it is on disk, so
a checkpoint cut off mid-write is never resumed from. --resume continues from the
newest complete checkpoint with the same arguments (it refuses if a setting that
affects training differs). The Trainer restores the optimizer, schedule and RNG and
skips the prompts already used, so the resumed run follows the same prompt order and
schedule as an uninterrupted one. Work after the last checkpoint (at most
--save-steps steps) is redone. To stop a run, send SIGTERM to its watchdog, which
passes it on.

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
    """DistillationTrainer that writes sample completions to a jsonl file."""

    def __init__(self, *args, completions_path=None, **kw):
        super().__init__(*args, **kw)
        self.completions_path = completions_path

    def _load_optimizer_and_scheduler(self, checkpoint):
        # On one GPU the Trainer loads the 8 GB AdamW state into CPU memory and then
        # copies it to the GPU. Here CPU and GPU share one memory pool, so that briefly
        # holds it twice and took a resume past the 30 GB limit. Load it straight onto
        # the GPU instead; load_state_dict then keeps those tensors without copying.
        opt = os.path.join(checkpoint or "", "optimizer.pt")
        sched = os.path.join(checkpoint or "", "scheduler.pt")
        if not (checkpoint and os.path.isfile(opt) and os.path.isfile(sched)):
            return super()._load_optimizer_and_scheduler(checkpoint)
        self.optimizer.load_state_dict(torch.load(opt, map_location=self.args.device, weights_only=True))
        self.lr_scheduler.load_state_dict(torch.load(sched, map_location="cpu", weights_only=True))
        gc.collect()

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


class MarkCheckpointComplete(TrainerCallback):
    """Trainer calls on_save only after the whole checkpoint is written, so the marker
    means 'safe to resume from'. A checkpoint without it was cut off mid-write."""
    def on_save(self, args, state, control, **kw):
        d = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        with open(os.path.join(d, COMPLETE), "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


COMPLETE = "COMPLETE"
# settings that change what is trained: a resumed run must match the original on all
RESUME_MUST_MATCH = ["student", "teacher", "prompts", "lr", "lr_scheduler", "warmup_steps",
                     "grad_accum", "max_steps", "save_steps", "max_completion_tokens",
                     "beta", "temperature", "seed"]


def latest_complete_checkpoint(out):
    done = [d for d in os.listdir(out) if d.startswith("checkpoint-")
            and os.path.exists(os.path.join(out, d, COMPLETE))
            and os.path.exists(os.path.join(out, d, "optimizer.pt"))]
    return os.path.join(out, max(done, key=lambda d: int(d.split("-")[1]))) if done else None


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
    # the model being trained: the stage-1 checkpoint chosen from the epoch evals
    ap.add_argument("--student", default=STUDENT)
    # the frozen model whose behaviour the student is pulled back toward
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--prompts", default=f"{ROOT}/dataset/distill_prompts_v2.jsonl")
    ap.add_argument("--out", default=None,
                    help=f"default {ROOT}/ncert_model_distill/models/gemma_3_1B_ncert_distill_v1; "
                         "dry runs default to a scratch dir")
    # peak learning rate for AdamW. TRL's default for full fine-tuning; 20x below stage
    # 1's 2e-5, because the goal is a small correction, not new learning
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--lr-scheduler", default="constant_with_warmup",
                    help="constant after warmup, so checkpoints along the run differ only in "
                         "how long they trained")
    # optimizer steps over which the LR ramps from 0 to --lr, so the first updates
    # (made before AdamW's moment estimates settle) stay small
    ap.add_argument("--warmup-steps", type=int, default=10)
    # prompts per optimizer step. The batch per forward pass is 1 (memory), so this
    # is also the effective batch. TRL generates all 16 answers at once at the start
    # of each step, then runs 16 forward/backward passes over them
    ap.add_argument("--grad-accum", type=int, default=16, help="prompts per optimizer step")
    ap.add_argument("--max-steps", type=int, default=-1, help="-1 = one pass over the prompts")
    # a checkpoint (weights only, ~4 GB) every this many optimizer steps
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--max-completion-tokens", type=int, default=2048,
                    help="matches the replay set and eval_retention, so normal long answers "
                         "finish and the student is trained on how they end")
    # which divergence: 1.0 = reverse KL(student || teacher), the on-policy distillation
    # objective; 0.0 = forward KL(teacher || student); in between = generalized JSD
    ap.add_argument("--beta", type=float, default=1.0, help="1.0 = reverse KL, 0.0 = forward KL")
    # sampling temperature for the student's answers, and the softmax temperature for
    # both distributions in the loss. 1.0 = the models' real distributions: lower would
    # sample answers the student would not normally give, which is no longer on-policy
    ap.add_argument("--temperature", type=float, default=1.0)
    # hard cap on this process's CUDA memory: going over raises an OOM error in this
    # process instead of exhausting the machine's shared memory
    ap.add_argument("--cuda-mem-cap-gb", type=float, default=26)
    # seeds the prompt shuffle and the sampling; same seed = same prompts in the same
    # order, which is what makes the LR sweep runs comparable
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="4 steps on the longest prompts, scratch dir")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run in --out from its newest complete checkpoint")
    ap.add_argument("--selftest", action="store_true",
                    help="student = teacher, 2 steps: the loss must be ~0, or the pipeline is wrong")
    a = ap.parse_args()

    if a.selftest:
        a.student, a.dry_run, a.lr = a.teacher, True, 0.0   # lr 0: both steps compare identical models
    if a.dry_run:
        job_tmp = os.environ.get("CLAUDE_JOB_DIR", ROOT + "/scripts/v3")
        a.out = a.out or os.path.join(job_tmp, "tmp", "distill_selftest" if a.selftest else "distill_dry")
        a.max_steps = 2 if a.selftest else 4
        a.save_steps = 2
    a.out = a.out or f"{ROOT}/ncert_model_distill/models/gemma_3_1B_ncert_distill_v1"

    manifest_path = os.path.join(a.out, "distill_manifest.json")
    resume_from = None
    if a.resume:
        if not os.path.exists(manifest_path):
            raise SystemExit(f"--resume: no run to resume in {a.out}")
        old = json.load(open(manifest_path))
        if old.get("finished"):
            raise SystemExit(f"--resume: the run in {a.out} already finished")
        diff = {k: (old["args"].get(k), getattr(a, k)) for k in RESUME_MUST_MATCH
                if old["args"].get(k) != getattr(a, k)}
        if diff:
            raise SystemExit(f"--resume: these settings differ from the original run "
                             f"(original, now): {diff}")
        resume_from = latest_complete_checkpoint(a.out)
        if resume_from:
            print(f"resuming from {resume_from}")
        else:
            # No checkpoint with full state yet: run again from step 0. Checkpoints
            # left by the stopped attempt (cut off mid-write, or weights-only from an
            # older version of this script) are moved aside, never overwritten.
            old_ckpts = [d for d in os.listdir(a.out) if d.startswith("checkpoint-")]
            if old_ckpts:
                stale = os.path.join(a.out, "stale_" + time.strftime("%Y%m%d_%H%M%S"))
                os.makedirs(stale)
                for d in old_ckpts:
                    os.rename(os.path.join(a.out, d), os.path.join(stale, d))
                print(f"moved {old_ckpts} to {stale}")
            print("no complete checkpoint yet: restarting this run from step 0")
    elif not a.dry_run and os.path.isdir(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} is not empty; pick a new --out (never overwrite a checkpoint), "
                         f"or pass --resume to continue the run in it")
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
        output_dir=a.out,                         # checkpoints, manifest, completions.jsonl
        learning_rate=a.lr,                       # peak LR (see --lr)
        lr_scheduler_type=a.lr_scheduler,         # constant after warmup (see --lr-scheduler)
        warmup_steps=a.warmup_steps,              # LR ramp length in optimizer steps
        per_device_train_batch_size=1,            # sequences per forward/backward pass. 1 keeps
                                                  # memory down: activations for one 2.8k-token
                                                  # sequence at a time
        gradient_accumulation_steps=a.grad_accum, # passes summed into one optimizer step; also
                                                  # how many answers TRL generates per step
        num_train_epochs=1,                       # at most one pass over the prompts
        max_steps=a.max_steps,                    # -1 = run the whole pass; >0 stops early
        max_completion_length=a.max_completion_tokens,  # longest answer the student may write
        temperature=a.temperature,                # sampling + loss temperature (see --temperature)
        top_p=1.0,                                # no nucleus cut-off: sample from the full
        top_k=0,                                  # distribution (0 = top-k off), so the student
                                                  # is trained on what it would really produce
        beta=a.beta,                              # 1.0 = reverse KL (see --beta)
        bf16=True,                                # bf16 mixed precision: accelerate wraps the
                                                  # model's forward() in bf16 autocast while
                                                  # weights, grads and AdamW stay fp32. Reaches
                                                  # generation, not TRL's loss pass (see top)
        gradient_checkpointing=True,              # keep only each layer's input in the forward
                                                  # pass and recompute the rest in the backward:
                                                  # ~30% more compute, far less activation memory
        logging_steps=1,                          # log loss/lengths every optimizer step
        save_strategy="steps",                    # save every save_steps optimizer steps
        save_steps=a.save_steps,
        save_only_model=False,                    # full state (~12 GB: weights 4 + AdamW 8 +
                                                  # scheduler + RNG) so a stopped run can resume
                                                  # exactly; evals only read the weights
        log_completions=True,                     # collect sample answers (written by Distiller.log)
        report_to="none",                         # no wandb/tensorboard
        seed=a.seed,                              # prompt shuffle + sampling (see --seed)
        shuffle_dataset=not a.dry_run,            # dry run keeps the longest-first order
        weight_decay=0.0,                         # no pull toward zero: the goal is to stay near
                                                  # the stage-1 weights, not shrink them
        max_grad_norm=1.0,                        # clip the gradient to norm 1 before each update.
                                                  # The dry run's raw norms were 8-11, so this is
                                                  # active; it stops a few odd answers from
                                                  # dominating a step
    )
    trainer = Distiller(
        model=student,
        teacher_model=teacher,
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        callbacks=[FreeMemoryAroundSaves(), MarkCheckpointComplete()],
        completions_path=os.path.join(a.out, "completions.jsonl"),
    )

    if a.resume:
        manifest = json.load(open(manifest_path))
        manifest.setdefault("resumes", []).append(
            {"from": resume_from, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        # sample completions logged after the checkpoint are redone; drop the old ones
        cpath = os.path.join(a.out, "completions.jsonl")
        if os.path.exists(cpath):
            last = int(resume_from.split("-")[-1]) if resume_from else 0
            keep = [l for l in open(cpath) if json.loads(l)["step"] <= last]
            with open(cpath, "w") as f:
                f.writelines(keep)
    else:
        manifest = {"args": vars(a), "n_prompts": n_prompts, "steps": steps,
                    "trl": trl.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(manifest, open(manifest_path, "w"), indent=2)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume_from)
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
    json.dump(manifest, open(manifest_path, "w"), indent=2)
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()
