# Reconstruct paid inspections and rollback costs


A training monitor saved 32 action transcripts in `/app/actions.json`. Write `/app/answer.json` as an object with the same run IDs. For each ID return the integer list `[charged, denied, executed, retained, saved]`.

Training starts with 4,704 updates. Each of six stages executes 64 updates before the decision. A successful inspection (2) charges one of two credits, leaving the stage open. Duplicate or over-budget inspections count as denied and act like keep (0), ending the stage. An undo (1) discards 16 updates. A restore (6) discards 64. Actions 3, 4 and 5 change training without discarding updates. All these interventions end the stage.

After two interventions, finish the remaining stages automatically. A normal finish includes a 32-update tail and always executes 5,120 updates. Stop (7) ends immediately without the tail. Ignore requests after termination. Retained updates equal executed updates minus all discarded updates. Saved updates equal 5,120 minus executed updates. All 32 rows must match.


Part of [ThetaBench](https://github.com/InfronAI/ThetaBench), under the MIT license.
