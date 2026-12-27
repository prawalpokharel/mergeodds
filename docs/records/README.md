# Records

Unedited outputs that back numbers in the main README.

- [pdm-2026-12-04.txt](pdm-2026-12-04.txt): the first run of
  `mergeodds pdm-project/pdm --since 2026-07-15` on 2026-12-04, with an empty cache and no token.
  The code of that day found two AI policy lines, in the other order.
- [reprint-2026-12-26.txt](reprint-2026-12-26.txt): the reports in the main README, printed on
  2026-12-26 by version 0.1.2. Each command is given above its output. The last one reads the
  recorded answers in `tests/fixtures/cache`, so it can be printed again from a checkout. The others
  read the cache of the runs on 2026-12-04 and 2026-12-09, which is not in the repository because it
  holds other people's account names and texts. The current code also tries an owner's pull request
  template without an extension, and that cache has no answer for it in `marshmallow-code/.github`.
  The report of `marshmallow-code/marshmallow` therefore says that some of the files were not read,
  while the outputs here are unchanged. Neither name existed there on 2026-12-18 (UTC).
- [rule-check-2026-12-26.txt](rule-check-2026-12-26.txt): the output of
  `python tools/check_policy_rules.py --offline` with the rules of 0.1.2, the eighth count. The
  seventh, on the same day with a first form of these rules, gave the same output line for line.
- [rule-check-2026-12-25.txt](rule-check-2026-12-25.txt): the same with the rules of 0.1.1. Those of
  0.1.0 gave the same numbers on 2026-12-17. In the sealed half one more repository agreed than with
  0.1.2.
- [rule-check-2026-12-09.txt](rule-check-2026-12-09.txt): the same check with the rules of
  2026-12-09. It sorted the labels into four coarse classes and did not score them one by one.
- [sentence-check-2026-12-26.txt](sentence-check-2026-12-26.txt): the output of
  `python tools/check_sentences.py` with the rules of 0.1.2.
- [earlier_count.py](earlier_count.py) and
  [earlier-count-2026-12-09.txt](earlier-count-2026-12-09.txt): the merged shares in "Compared
  with an earlier count", with the states of 2026-11-17 rebuilt from the merge and close dates.
