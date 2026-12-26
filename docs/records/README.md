# Records

Unedited outputs that back numbers in the main README.

- [pdm-2026-12-04.txt](pdm-2026-12-04.txt): the first run of
  `mergeodds pdm-project/pdm --since 2026-07-15` on 2026-12-04, with an empty cache and no token.
  The code of that day found two AI policy lines, in the other order.
- [reprint-2026-12-25.txt](reprint-2026-12-25.txt): the reports in the main README, printed on
  2026-12-25 by the current code. Each command is given above its output. The last one reads the
  recorded answers in `tests/fixtures/cache`, so it can be printed again from a checkout. The others
  read the cache of the runs on 2026-12-04 and 2026-12-09, which is not in the repository because it
  holds other people's account names and texts. The current code also tries an owner's pull request
  template without an extension, and that cache has no answer for it in `marshmallow-code/.github`.
  The report of `marshmallow-code/marshmallow` therefore says that some files could not be read,
  while the outputs here are unchanged. Neither name existed there on 2026-12-18 (UTC).
- [rule-check-2026-12-25.txt](rule-check-2026-12-25.txt): the output of
  `python tools/check_policy_rules.py --offline` with the current rules. The rules of release 0.1.0
  gave the same numbers on 2026-12-17. The part that leaves out six repositories is new.
- [rule-check-2026-12-09.txt](rule-check-2026-12-09.txt): the same check with the rules of
  2026-12-09. It sorted the labels into four coarse classes and did not score them one by one.
- [sentence-check-2026-12-25.txt](sentence-check-2026-12-25.txt): the output of
  `python tools/check_sentences.py` with the current rules.
- [earlier_count.py](earlier_count.py) and
  [earlier-count-2026-12-09.txt](earlier-count-2026-12-09.txt): the merged shares in "Compared
  with an earlier count", with the states of 2026-11-17 rebuilt from the merge and close dates.
