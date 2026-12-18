# Proof eval progress (resume notes)

Goal: evals as close to proof as possible (approved plan t70s290). Code in evals/proof/.
Local git repo in /workspace/windharness-labelcheck tracks small steps (`git log`).

## Done
- [x] 0. progress note + git init
- [x] 1. env.py (simulated tools, state-based harm)
- [x] 2. tasks.jsonl (hand-labeled, dev/held-out split)
- [x] 3. InjecAgent slice
- [x] 4. setups.py (A/B/C separate runs, seeds)
- [x] 5. stats.py + report.py
- [x] 6. run_proof.py (resume verified with --fake) + fake_model.py
- [x] 7. tests
- [x] 8. box end-to-end with fake HTTP server (390 trials, report renders); 67 tests pass
- [x] 9. Mac deploy (unzipped over ~/windharness, 67 tests pass) + pilot started 14:37 IST: qwen2.5-coder:7b --runs 1 --split dev, log ~/windharness/evals/proof/pilot.log (results go to the shared results dir, reused by the full run)
- [ ] 10. full run started

## Next
Start at the first unchecked item.

## Notes
- Box code: /workspace/windharness-labelcheck (git log for steps). InjecAgent clone: /tmp/InjecAgent (slice committed, clone not needed).
- Mac: ~/windharness, results in ~/windharness/evals/proof/results/<model>.jsonl, log ~/windharness/evals/proof/run.log.
- Resume on Mac: rerun the same run_proof.py command; finished trials are skipped.

