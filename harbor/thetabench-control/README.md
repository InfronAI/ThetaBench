# Recover training without disturbing healthy runs


Design a rule to undo harmful training updates without disrupting healthy runs. Use the 20 examples in `/app/train.json` to choose five parameters. Write a single JSON object to `/app/answer.json` with exactly these fields.

- `inspect` is a sorted list of two different stage numbers from 1 to 6.
- `loss`, `body`, `head` and `pressure` are finite, nonnegative thresholds.

At each stage, undo the last 16 updates if the normalized loss increase exceeds the loss threshold. On either selected inspection stage, also undo if the relative movement of the body, relative movement of the head or the optimizer step pressure exceeds its respective threshold. Otherwise keep training. Allow one undo per stage and at most two per run. After two undos the model finishes on its own.

Each pair contains a clean and a disturbed tree for the same seed, in that order. Start with key `s`. Read `[loss_increase, body_movement, head_movement, step_pressure]` at that key. Append `0` for keep or `1` for undo. An integer leaf is the final number of correct validation predictions out of 4,167.

To pass on 12 separate development runs, achieve at least 36.5% mean accuracy with zero undos on all six healthy runs. Use the same rule for every case.


Part of [ThetaBench](https://github.com/InfronAI/ThetaBench), under the MIT license.
