# Method of the comparison

The [README](../README.md) shows the results. This page says how the claims were chosen, what each model received, and how an answer became a score.

## Claims

[TabFact](https://github.com/wenhuchen/Table-Fact-Checking) holds claims that people wrote about Wikipedia tables. Each example has a caption, a table, one claim and a label, ENTAILED or REFUTED.

The sample has 120 claims about 120 different tables: 25 of each label from the simple part of TabFact and 35 of each label from the complex part. So 60 claims are true and 60 are false.

- Source: the official test tables at commit `2ab782ba42b5808076ac91fec846473aa5315a79`, drawn with seed 20260925.
- 168 cases that were seen in earlier work are excluded, by table ID, page address and content.
- Nothing was filtered by length, topic, kind of question or model answer.
- The labels are the original ones, also where they look wrong.

`config/dataset.json` records this selection and the hash of the sample. The page of `make demo` shows every table in full.

## The three ways to judge

| Way | Name in the files | What the model receives | What it returns |
|---|---|---|---|
| Jev | `jev/direct` | the claim, the whole table, the rules for reading a table and the checking instructions | a probability for each label |
| One call | `…/direct_guided` | the same table, rules and instructions, worded for its API | a JSON label |
| Two calls (SGR) | `…/sgr` | call 1: the same table and the rules. Call 2: the checks and only the columns that they name | call 1: 1 to 8 checks with their columns. Call 2: for each check a finding, cell IDs and a status, and whether the checks cover the whole claim |

For Jev, code takes the label with the higher probability. In the second way, code reads the label. In the third way no model writes the final label. Code does it:

1. The answer is invalid if a condition of the claim has no check, or if a check has no answer.
2. The answer is invalid if a cited cell is not in the columns that the check received.
3. One REFUTED check makes the claim REFUTED. If all checks are SUPPORTED, the claim is ENTAILED.

Code cannot verify that the checks mean the same as the claim, or that a finding is true.

The comparison does not give each model the same amount of computation. The two-call way writes more tokens, so its advantage is not proof that the schema alone helps.

## Models

| Judge | Name in the files | Requested model | Settings |
|---|---|---|---|
| Jev | `jev` | `typesafe/jev-1.13`, returned as `typesafe/jev-1.13-20260917` | Decisions API of OpenRouter |
| GPT-5.6 Luna | `luna` | `openai/gpt-5.6-luna` | OpenRouter, only the provider OpenAI; strict JSON Schema; reasoning off |
| GPT-5.6 Terra | `terra` | `openai/gpt-5.6-terra` | the same as Luna |
| DeepSeek Flash | `deepseek-json` | `deepseek-flash`, at that time DeepSeek-V4.1-Flash | API of DeepSeek; JSON mode, schema checked in code; thinking off |

`config/article.json` holds all settings and the prices of 20 September 2026. Only Jev has a name that fixes the version. The other names can point to a new model later.

## Calls

- One attempt for each call. There are no retries and no repaired answers.
- At most two calls at a time for each model, 120 seconds for a call, jobs in a fixed random order.
- Output limits: 7,168 tokens for one call, 3,072 for the checks, 4,096 for the answers to them.
- The six LLM rows were recorded together. Jev ran separately on the same claims.

## Scores

- The main number is right answers of all 120. An invalid answer or a failed call counts as wrong.
- The 95% intervals come from 10,000 random samples of the 120 tables, drawn with replacement. They are not corrected for the number of comparisons.
- A price is the recorded number of tokens times the recorded tariff. It is not an invoice. Where the provider does not say how a cached token was charged, the files hold a lower and an upper price.
- A time is the sum of the calls of one answer, without the time in the queue.

## Files and scripts

`src/judge_bench/article.json.gz` holds 840 answers and 1,200 calls of seven configurations. No answer, error, price or time was removed. The raw HTTP traffic is not public; the hashes of its files are in `results/current/provenance.json`.

| Command | What it does |
|---|---|
| `uv run --locked python scripts/tabfact_audit.py RUN` | builds every request and every verdict of a run again from the raw answers |
| `uv run --locked python scripts/tabfact_review.py RUN OUT` | writes the page with all claims for a run |
| `uv run --locked python scripts/tabfact_bundle.py RUN OUT --jev-run RUN` | packs a run into the format of `article.json.gz` |
| `uv run --locked --extra groundedness python scripts/tabfact_compare.py --runs RUN RUN --out OUT` | compares runs that were recorded separately |
