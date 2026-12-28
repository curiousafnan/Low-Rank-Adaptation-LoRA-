# Day 57 learnings

- Run 1: answer loss improved 0.003 nats/token in 225 steps. The Pakistan continuation did not stop.
- Rerun: answer loss improved 1.7816 nats/token. END loss 0.1131; stop rate 100.0%.
- Day 56 full fine-tune best answer loss: 1.4991.
- Scale 0.01 shrinks the adapter's output contribution. The frozen END row can only be reached by changing hidden states.
- This rerun changed scale, learning rate, and the four chat rows together, so we cannot isolate one cause.
- The first GPT-2 version used PEFT. The final version uses the hand-written wrapper.
- Most of the code was AI-written. Day 57 does not count as a completed blind build.
