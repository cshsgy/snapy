# Gate 6 (CANOE-147) old-value check: independent read of the 138 cited values

Inputs are Jiheng's published files on jihenghu/snapy (not copied here): `canoe147-check-record/` at commit `9f69e93554008b568b3cb6a36309d8cf8536d01d` (record `2e7c06ec…`, 22 December output `2f36e3eb…`, one-thread `00e6a4cb…`, four-thread `038272ee…`), `canoe147-check-record/source-files/` at `ad05a2b50e4137f59d7f951835865049cd8aba76` (`options_eval.json` `dd6d0918…`, `gate6_scores.json` `e53a9336…`, `colweight_ps.json` `87f1ed05…`), `canoe147-check-record/rules-files/` at `8c1ea42bcd47909ee09c88c6d57c4faf8c7f865c` (`ADDENDUM_RULED.md` `b70ee885…`, `RULES.md` `dc1ca59d…`). Download them raw into `gh/`, `gh2/`, `gh3/` and verify the SHA-256s before running.

- `compare490.py <22dec.json> <1thread.json> <4thread.json>`: flattens the three outputs to leaf values and compares them (490 leaves; one thread 490/490 equal; four threads 479 equal, 11 different, all C96 or C48-C96 orders).
- `check118.py <record.md> <srcdir> <4thread.json>`: section 9 parts A and B (72 + 46 rows): the cited source line holds the Recorded value, the Reproduced value is a leaf of the four-thread output, the tabulated abs/rel differences agree, and each row is within the record's section 5 tolerances.
- `check20.py <record.md> <rulesdir> <4thread.json> <srcdir>`: part C (20 rounded copies): printed value on the cited document line (parsed), full value present in the outputs, full rounds to printed.
- `perrow.py`: per-row CSVs (`rows_118.csv`, `rows_20.csv`).
- `collect.py`: the earlier Slack-text collector (superseded by the GitHub copy).
- `findings_*.txt`, `findings_all138.md`: the outputs of the run on 2026-12-24.

Result: all 138 rows pass. The read covers the published files only, not the scorer, the substitute grid or whether the original grid equalled the substitute. It is evidence for Cheng's ruling, not a ruling.
