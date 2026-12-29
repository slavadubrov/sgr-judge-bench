# sgr-judge-bench

Four models decided whether 120 claims about Wikipedia tables are true. This repository holds their recorded answers, prices and times. You can open every claim and compute the scores again without a network or an API key.

It is for engineers who choose a model as an automatic judge. The question behind it: is a small model that returns only probabilities enough, or do you need a language model, and does a second call help?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/one-claim.dark.svg">
  <img alt="The claim says that only three of the matches took place at Brisbane Cricket Ground. The table shows one. Jev returns the probability 0.98 for REFUTED, which is right. DeepSeek Flash with one call returns ENTAILED, which is wrong. With two calls it first writes a check, then counts the matches in the venue column and returns REFUTED." src="docs/diagrams/one-claim.svg" width="840">
</picture>

- **Jev** (`typesafe/jev-1.13`) returns a probability for each label and no text. Code takes the higher one.
- **One call**: a language model reads the claim and the table and returns a JSON label. Its reasoning mode is off.
- **Two calls, SGR** (schema-guided reasoning): the first call writes checks and names the columns for each check. Code cuts the table to these columns. The second call answers each check and cites cells. Code verifies that the cells exist and computes the label: one refuted check refutes the claim.

ENTAILED means that the claim follows from the table. REFUTED means that it is false.

## Open the recorded run

You need [uv](https://docs.astral.sh/uv/) and Make.

```sh
make setup
make demo
open work/demo/review.html   # Linux: xdg-open
```

The page lists the 120 claims with their full tables and the answer of each one-call judge. It has a search field. The same folder has the prompts, the scores and all 840 answers as files.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/all-840-decisions.dark.svg">
  <img alt="Seven rows with 120 claims each. DeepSeek Flash with one call wrongly rejects 17 true claims, Luna 13. With two calls they reject 3 and 2." src="docs/diagrams/all-840-decisions.svg" width="840">
</picture>

- The two cheap language models with one call make most of their errors in one direction. They reject true claims: 17 of 20 errors of DeepSeek Flash and 13 of 18 errors of Luna.
- A second call lifts DeepSeek Flash from 100 to 114 right answers. Terra with two calls reaches the same number at 22 times the price.
- Jev is the cheapest and the fastest judge. It has more right answers than the cheap models with one call.

| Judge | Calls | Right of 120 | Jev minus this judge, percentage points [95% interval] | USD per 1,000 claims | Median / p95 time |
|---|---:|---:|---:|---:|---:|
| Jev 1.13 | 1 | 110 | | 0.093 | 0.35 / 0.51 s |
| DeepSeek Flash | 1 | 100 | +8.3 [+1.7, +15.0] | 0.169 | 0.74 / 1.04 s |
| DeepSeek Flash | 2 | 114 | −3.3 [−9.2, +2.5] | 0.359 | 2.44 / 3.37 s |
| GPT-5.6 Luna | 1 | 102 | +6.7 [+0.8, +12.5] | 0.326–0.340 | 1.08 / 1.50 s |
| GPT-5.6 Luna | 2 | 111 | −0.8 [−6.7, +5.0] | 0.828–0.864 | 2.98 / 4.40 s |
| GPT-5.6 Terra | 1 | 112 | −1.7 [−6.7, +3.3] | 3.256–3.404 | 1.10 / 1.35 s |
| GPT-5.6 Terra | 2 | 114 | −3.3 [−8.3, +0.8] | 7.715–8.103 | 3.37 / 4.67 s |

An interval that contains zero means that 120 claims are too few to say which judge is better.

## What a probability is good for

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/jev-probability.dark.svg">
  <img alt="120 dots over the probability that Jev gave to the label ENTAILED. All 73 claims at 0.05 or below and at 0.95 or above are right. The 47 claims between them hold all ten errors." src="docs/diagrams/jev-probability.svg" width="840">
</picture>

Jev was at least 95% sure on 73 claims, and all 73 answers are right. A system could accept such answers and send the other 47 claims to a second judge. This rule is an idea and not a result: the 95% limit was chosen after the answers were known.

## Limits

- The sample was used before in this work. Treat the numbers as a first look and not as a final test.
- One kind of input: a claim and one table. The result says nothing about long answers or several documents.
- Some labels may be wrong. All seven configurations miss the same two claims.
- Prices are tokens times the tariff of 20 September 2026. Jev ran at another time than the language models.
- DeepSeek now serves a newer model under the name `deepseek-flash`. A new run will give other answers.

[docs/method.md](docs/method.md) describes the sample, the settings of each model, the scoring rules and the scripts.

## Run the judges yourself

Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY` and `DEEPSEEK_API_KEY`. Then test the keys with three small claims, and run all 120:

```sh
uv run --locked judge-bench run --live --canaries --out work/keys --budget-usd 1
uv run --locked judge-bench run --live --cases work/demo/cases.json --out work/run --budget-usd 5
```

The full run cost USD 1.60 at the recorded prices. Before each call the program holds back the highest possible price of that call, so the limit must be higher than the real price. It saves every answer at once. `uv run --locked judge-bench report --run work/run` scores an interrupted run.

To judge with other models, copy `config/article.json`, change the entries and pass the file with `--models`. To judge other claims, write a file like `work/demo/cases.json`.

## Development

`make help` lists the targets. `make check` runs Ruff, Pyrefly, Skylos, the tests and a search for private data in the committed files. The tests need no network.

| Path | Content |
|---|---|
| `src/judge_bench/sgr.py` | prompts, schemas and the rules that combine the checks |
| `src/judge_bench/tabfact.py`, `adapters.py` | live runs, budget, requests to the providers |
| `src/judge_bench/score.py` | scores and intervals |
| `results/current/` | scores and answers of the recorded run |
| `src/judge_bench/groundedness/` | an older experiment on RAGTruth and ANLI without published results |

The code has the [MIT license](LICENSE). The tables and claims come from [TabFact](https://github.com/wenhuchen/Table-Fact-Checking) and have [its MIT license](src/judge_bench/TABFACT_LICENSE.txt).
