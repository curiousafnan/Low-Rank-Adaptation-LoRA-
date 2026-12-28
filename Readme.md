# Day 57 — LoRA from Scratch on GPT-2

A hand-written LoRA wrapper for GPT-2's fused Q/K/V projection (`c_attn`), compared with Day 56's
full fine-tune on the same SFT data, chat format and answer-only loss mask.

## The idea

```
W' = W + (α / r) · B · A        A: (r × 768), random    B: (2304 × r), zeros
```

- W stays frozen; only A and B train. B starts at zero, so the model is unchanged at step 0.
- GPT-2's `Conv1D` stores its weight as (in, out), so the merge adds `(B·A)ᵀ`.
- After training, `merge()` folds the update into W: no extra cost at inference.

## Checks (all pass)

- Trainable count matches the hand count: 12 × (768 + 2304) × r
- Only `c_attn.A` / `c_attn.B` (and, in run 2, the 4 chat-token rows) require gradients
- Logits bitwise identical to base GPT-2 at initialization
- One update changes the output; zeroing B restores it exactly
- Adapter save/reload round-trips; merged and unmerged logits agree

## Results — single seed each

| | Full SFT (Day 56) | LoRA run 1 | LoRA run 2 |
|---|---|---|---|
| Rank / scale / lr | — | 1 / 0.01 / 5e-5 | 1 / 1.0 / 1e-3 |
| Chat-token rows | trained | frozen | trained |
| Trainable parameters | 124,442,880 | 36,864 | 39,936 (0.032%) |
| Best answer loss (epoch) | **1.499** (2) | 3.325 (5) | **1.547** (5, still falling) |
| `<|end|>` loss at that epoch | 3.56 | 15.56 | 0.11 |
| Stop rate | — (not measured at epoch 2) | 0% | 100% |
| Pakistan (held out) | "Lisbon" (epoch 5) | did not stop | "Punjab", stopped |

Best epoch chosen by validation **answer** loss for every run (the Day 56 lesson).

## Learnings

**Run 1 learned nothing (0.003 nats in 225 steps), for two reasons:**

1. **Scale 0.01.** Adam moves B by roughly the learning rate per step whatever the gradient size,
   so B grows at the same pace at any scale; the scale then multiplies the adapter's effect on the
   output. Scale 0.01 means a 100× smaller change than scale 1.
2. **Frozen `<|end|>` row.** GPT-2 ties input and output embeddings, so the `<|end|>` score is
   hidden state · `<|end|>` row. With the row frozen at its mean initialization, LoRA could only
   reach it by changing hidden states. Real setups that add tokens also train those rows
   (`modules_to_save` in `peft`).

**Run 2 changed scale, learning rate and the chat rows together**, so the improvement can't be
attributed to any one of them.

**Predictions for run 2 all underestimated the result** (answer gain 0.3–1.0 → 1.78; `<|end|>` loss
1–4 → 0.11; stop rate 25–60% → 100%). With 0.03% of the parameters, LoRA came within 0.05 nats
of the full fine-tune. Consistent with Day 56: this SFT mostly changes format, and the change is
low-rank.

**Still format, not facts:** "Punjab" for Pakistan's capital, stopped cleanly.

## Honest record

- The first GPT-2 version used `peft`; the final one uses the hand-written wrapper.
- Stuck once on a placeholder path (`your_day56_run`).
- Most of the code was AI-written. Day 57 does not count as a completed blind build.

## Open items

- Run 2 for more epochs: has LoRA converged, and does it overfit later than the full fine-tune?
- Isolate the cause: scale 1 with frozen rows, and frozen-scale with trainable rows
- Rank sweep (r = 1, 8, 32)
- Three seeds before claiming the 0.05-nat gap means anything