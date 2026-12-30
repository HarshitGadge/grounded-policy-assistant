# Grounded Policy Assistant

An agentic RAG assistant for U.S. regulations. It answers a question only from the
regulation text it retrieves, cites the exact paragraph each claim rests on
(for example `12 CFR 1005.6(b)(1)`), and says it can't answer when the text doesn't
support one. Retrieval quality is measured with [RAGBench](https://github.com/HarshitGadge/ragbench).

> Status: early. It builds the citable regulation corpus, searches it in Qdrant,
> answers with citations or refuses, and is evaluated with RAGBench in CI.
> This README only shows numbers produced by runs in this repository.

## The corpus

The text comes from the [electronic Code of Federal Regulations](https://www.ecfr.gov)
(eCFR), a U.S. government work in the public domain. Every build is pinned to an eCFR
date, so the same date and parts always give the same text.

By default the corpus holds four consumer-finance regulations from the CFPB, with
their appendices and official interpretations:

| Part | Regulation | Covers |
| --- | --- | --- |
| 12 CFR 1002 | Regulation B | Equal credit opportunity |
| 12 CFR 1005 | Regulation E | Electronic fund transfers, card and transfer errors |
| 12 CFR 1016 | Regulation P | Privacy of consumer financial information |
| 12 CFR 1030 | Regulation DD | Truth in savings |

### How text becomes citable chunks

1. **Paragraph labels.** eCFR publishes each paragraph with its own marker, such as
   `(b)(1)` or `(ii)`. A small state machine follows the CFR's outline levels
   `(a)` → `(1)` → `(i)` → `(A)` and gives every paragraph its full label. Markers that
   could be a letter or a roman numeral, like `(i)` after `(h)(1)`, are settled by the
   marker that follows.
2. **Chunks follow the regulation's structure.** A chunk never mixes two top-level
   paragraphs such as `(a)` and `(b)`, and it is split further when it passes
   `--max-chars` (1,500 by default).
3. **Each chunk is cited by the deepest paragraph that holds all of its text**, so a
   chunk with `(b)(1)(i)` and `(b)(1)(ii)` is cited as `12 CFR 1005.6(b)(1)`.
4. **Appendices and interpretations.** Appendix chunks follow the appendix's own
   headings, and official interpretations are cited the way the CFPB cites them, as
   `comment 6(b)(1)-2`.
5. **Notes are left out.** Source citations, editorial notes and footnotes are not
   regulation text and are skipped.

Each chunk's text starts with its citation and section heading, so a retrieved chunk
says where it comes from.

## Quick start

```bash
pip install -e '.[dev]'
policy-assistant corpus build --date latest          # Regulations B, E, P and DD
policy-assistant corpus build --date 2026-11-01 --part 12:1026 --out data/reg-z
policy-assistant corpus stats data/corpus --show 3
```

The build writes three things to `--out` (default `data/corpus`):

- `corpus.jsonl`: one chunk per line in the [BEIR](https://github.com/beir-cellar/beir)
  corpus layout (`_id`, `title`, `text`), plus `citation`, `section`, `paragraphs` and
  `date`. RAGBench and other BEIR tools read it as is.
- `manifest.json`: the eCFR date, each part's source URL and SHA-256, and the counts.
- `raw/`: the downloaded XML, which a rebuild reuses instead of downloading again.

## Search it in Qdrant

```bash
pip install -e '.[fastembed]'
policy-assistant index build --corpus data/corpus --qdrant data/qdrant
policy-assistant search "How long does a bank have to investigate a transfer error?" -k 5
policy-assistant search "Can a creditor ask about marital status?" --part 1002
```

- **Embeddings.** Chunks are embedded with
  [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) through
  [fastembed](https://github.com/qdrant/fastembed), which runs on the CPU with no API key.
  `--model` takes any other fastembed model. Each chunk is embedded with its citation line
  first, so a question that names a section can match it.
- **Qdrant.** One point per chunk, with cosine distance. The point id comes from the chunk
  id, so rebuilding the same corpus gives the same points. The payload holds the citation,
  section, part, eCFR date and text, so a result can be quoted and cited directly.
  `--qdrant` keeps the index in a local folder; `--url` uses a Qdrant server instead.
- **The index remembers its encoder.** The collection records the model that built it,
  `search` uses that model, and a search with a different one is refused, because vectors
  from two models can't be compared.
- **RAGBench.** `policy_assistant.retriever:QdrantRetriever` is a RAGBench retriever, so
  the same retrieval can be scored on any BEIR-format dataset:

  ```bash
  ragbench run --data path/to/beir-data \
      --retriever policy_assistant.retriever:QdrantRetriever
  ```

## Add PDFs that aren't in eCFR

The regulations come from eCFR as XML, which marks every paragraph, so they never go
through a PDF parser. Other documents people ask about, such as a CFPB compliance guide
or a supervisory bulletin, are often only published as PDF. `corpus pdf` turns them into
a corpus folder in the same layout, which `index build` can index next to the regulations:

```bash
pip install -e '.[pdf]'
policy-assistant corpus pdf guide.pdf --title "CFPB Prepaid Rule compliance guide" \
    --doc-id prepaid-guide --out data/pdf-corpus
policy-assistant index build --corpus data/corpus --corpus data/pdf-corpus --qdrant data/qdrant
policy-assistant search "When is a short form disclosure required?" --part prepaid-guide
```

- **Two parsers.** `--parser text` (the default) reads the PDF's own text layer with
  [pypdfium2](https://github.com/pypdfium2-team/pypdfium2). It is fast and needs no model,
  but it finds no headings or tables, and nothing on a scanned page.
  `--parser docling` runs IBM's
  [Granite Docling V2](https://huggingface.co/ibm-granite/granite-docling-v2-500m)
  (500M parameters, Apache 2.0) on an image of each page. It writes DocLang, which
  [docling-core](https://github.com/docling-project/docling-core) turns into Markdown with
  headings and tables. `--parser docling:ibm-granite/granite-docling-v2-2b` uses the
  larger model. Install it with `pip install -e '.[docling]'`; it uses a GPU when there is
  one and runs, much more slowly, on the CPU otherwise.
- **Citations.** A chunk never crosses a page and keeps the closest heading above it, even
  one on an earlier page, so it is cited as `<title>, p. <page>, <heading>`. `--title`
  sets the title (default: the PDF's own, or its file name), and `--doc-id` sets the id
  that `--part` filters on (default: the file name).
- **Pages are saved.** Each converted page's Markdown is kept under `pages/` in the output
  folder, so a rebuild of the same PDF with the same parser converts nothing again.
  `--pages 1-3,7` converts only those pages.

The [Docling](.github/workflows/docling.yml) workflow runs the model on a CPU runner: a
test on a generated page, then both parsers on a few pages of the CFPB's Prepaid Rule
compliance guide, with a table comparing what each one found.

## Ask it

```bash
export ANTHROPIC_API_KEY=...       # each question is one or two billed API requests
policy-assistant ask "How much can a consumer lose if they report a lost debit card within two business days?"
policy-assistant ask "Can a creditor ask about marital status?" --part 1002 --json
policy-assistant ask --answerer extractive "What is a preauthorized transfer?"   # no model, no key

export OPENROUTER_API_KEY=...      # any model on OpenRouter; the default is a free one
policy-assistant ask --answerer openrouter "What is a preauthorized transfer?"
policy-assistant ask --answerer openrouter:<model id> "What is a preauthorized transfer?"
```

An answer is a list of short claims, each with numbered citations, then the sources:

```
<claim> [1]
<claim> [1][2]

Sources:
[1] 12 CFR <section and paragraph>
[2] 12 CFR part <part>, Supplement I to Part <part>, comment <number>
```

The agent is a [LangGraph](https://github.com/langchain-ai/langgraph) graph
(`policy_assistant.agent.PolicyAgent`):

```
retrieve -> grade --(nothing relevant)--------------------------> refuse
              \--> generate -> verify --(every claim cited)-----> answer
                       ^          |----(a claim lost its source)-> generate (once more)
                       |__________|----(the text doesn't answer)-> refuse
```

- **retrieve** takes the `-k` closest chunks; **grade** drops any scoring under
  `--min-score`, and refuses without calling a model if none are left.
- **generate** asks Claude (`claude-opus-5-5` by default; `--answerer claude:<model id>`
  picks another) for an answer in a fixed JSON schema: either claims that each cite the
  passages they rest on, or `answerable: false` with a reason. The schema only allows
  citations of the passages Claude was shown, and the prompt tells it to refuse rather
  than answer from its own knowledge.
- **verify** keeps a claim only if it cites a chunk that was retrieved. If it drops one,
  Claude gets one more try with a note saying which; if no claim survives, the agent
  refuses. So every citation in an answer points at text the agent actually read.
- A refusal says why: `no_passages`, `unsupported` (Claude said the text doesn't answer),
  `uncited`, or `model_refused` (Claude declined the request; the API's server-side
  fallback is on, so it first retries on Anthropic's recommended fallback model).

`--answerer openrouter` runs the same graph with a model on
[OpenRouter](https://openrouter.ai), through its OpenAI-compatible chat completions API,
with the same prompt and answer schema. The model is `nvidia/nemotron-3.5-super-vl:free`
unless `--answerer openrouter:<model id>` or `OPENROUTER_MODEL` names another. It asks
for structured outputs (a strict JSON schema, routed only to providers that support
it), and if the model has no such provider it falls back to asking for the JSON in the
prompt. OpenRouter limits free models to a few requests a day per account (50 a day,
according to its FAQ, unless the account has bought credits), retries are spaced out on
a rate limit, and free endpoints may keep prompts; the prompts here are public
regulation text and the question.

`--answerer extractive` swaps Claude for a baseline that quotes the single best-matching
sentence, or refuses when no sentence covers most of the question's words. It calls no
model, so the tests and CI can run the whole graph without a key; it is the floor that
Claude has to beat in the evaluation.

## Landing page

[`streamlit_app.py`](streamlit_app.py) is a one-page site for the project: what it does,
the scores from the Results section below (each linked to its CI run), a box to ask it a
question with example questions (one out of scope, to show a refusal), the agent's graph
and the four regulations it reads.

```bash
pip install -e '.[app]'
streamlit run streamlit_app.py
```

On first start it builds the index itself: it downloads the four parts from eCFR as of
2026-11-01 and embeds them in an in-memory Qdrant collection.
It answers with the extractive answerer, so it needs no key. If `OPENROUTER_API_KEY` is
set, visitors can also pick the free OpenRouter model, which shares that account's daily
limit for free models.

To put it online with [Streamlit Community Cloud](https://streamlit.io/cloud): sign in
with GitHub, choose **Create app**, pick this repository, branch `main` and main file
`streamlit_app.py`. It installs from [`requirements.txt`](requirements.txt). Add
`OPENROUTER_API_KEY` under the app's **Secrets** only if you want the model option.

CI renders the page with Streamlit's test runner on a small fixture corpus, and the live
job runs it on the real corpus and asks it every example question.

## Evaluation

The questions are hand-written and live in
[`src/policy_assistant/data/questions.jsonl`](src/policy_assistant/data/questions.jsonl):
49 in-scope questions across Regulations B, E, P and DD, each labeled with the one CFR
section that answers it, and 12 out-of-scope questions that nothing in the corpus
answers (some far off, like highway speed limits, some close, like check holds under
Regulation CC or credit card late fees under Regulation Z, which aren't in the corpus).

```bash
policy-assistant eval build --corpus data/corpus --out data/regulations-qa
ragbench run --data data/regulations-qa --retriever policy_assistant.retriever:QdrantRetriever \
    --param model=BAAI/bge-small-en-v1.5 --name qdrant-bge-small --out results/retrieval__qdrant.json
ragbench run --data data/regulations-qa --retriever ragbench.retrievers.bm25:BM25 \
    --name bm25 --out results/retrieval__bm25.json
ragbench report results/retrieval__*.json
policy-assistant eval agent --answerer extractive          # or claude, openrouter:<model id>
policy-assistant eval report results/agent__*.json
```

`eval build` turns the labels into relevance judgements over the built corpus: every
chunk of the labeled section, and every official interpretation of it in Supplement I,
counts as relevant. It fails if a labeled section has no chunk, so a wrong label can't
quietly lower the score. It writes a BEIR folder, so [RAGBench](https://github.com/HarshitGadge/ragbench)
scores retrieval with no conversion, with bootstrap confidence intervals.

Relevance is judged per section, and a section can have more relevant chunks than fit
in the top 10, so recall@10 can't reach 1 for those questions. The agent reads the top 5
chunks, so the measures that matter for it are MRR@10 (how high the first relevant chunk
ranks) and recall@5 (how much of the section those 5 chunks cover).

`eval agent` asks the agent every question. An in-scope question counts as correct when
the agent answers and cites at least one chunk of the labeled section; an out-of-scope
question counts as correct when it refuses. CI runs it with the extractive answerer
only, since the model answerers are billed per question (Claude) or limited to a few
requests a day (OpenRouter's free models).

A model answerer can be scored over several days. `eval agent` saves the result after
every question; `--resume` keeps the questions already in `--out` and asks only the rest,
and `--max-requests N` stops before an OpenRouter model would go over N requests. The run
also stops, keeping what it scored, when OpenRouter says the day's free requests are used
up. A malformed reply counts as a wrong answer (an `error` row). The result says whether
it is `complete` and, if not, why it stopped; `eval report` marks a partial one.

```bash
policy-assistant eval agent --answerer openrouter --resume --max-requests 45
```

The [Score a model answerer](.github/workflows/score-answerer.yml) workflow does this in
CI, keeping progress in the Actions cache between runs, on a corpus pinned to one eCFR
date so every day scores the same text.

### Results

From [CI run 46043610493](https://github.com/HarshitGadge/grounded-policy-assistant/actions/runs/46043610493)
(commit 6b7fcd0), on the default corpus built from eCFR in that run. The result files are
the run's `results` artifact. 95% bootstrap intervals are in parentheses.

Retrieval, scored by RAGBench on the 49 in-scope questions (40 sections, 1,050 relevant
chunks in all, 3 to 187 per question):

| retriever | nDCG@10 | recall@5 | recall@10 | recall@100 | MRR@10 | p50 ms |
|---|---|---|---|---|---|---|
| BM25 (RAGBench's) | 0.4505 (0.375 to 0.530) | 0.1698 (0.133 to 0.213) | 0.2634 (0.211 to 0.320) | 0.5966 (0.527 to 0.667) | 0.6872 (0.577 to 0.790) | 1.06 |
| Qdrant, bge-small-en-v1.5 | 0.5894 (0.526 to 0.653) | 0.2476 (0.198 to 0.305) | 0.3595 (0.294 to 0.427) | 0.7056 (0.637 to 0.770) | 0.8714 (0.785 to 0.946) | 14.52 |

`ragbench compare` (paired bootstrap, 49 questions): dense retrieval beats BM25 on
nDCG@10 by +0.1389 (95% CI +0.0914 to +0.1900), on recall@5 by +0.0778 (+0.0406 to
+0.1206), on recall@10 by +0.0961 (+0.0483 to +0.1469) and on MRR@10 by +0.1842 (+0.0960
to +0.2729), all significant.

recall@5 needs RAGBench's `--recall-k`, which is on its main branch but not yet in a PyPI
release, so CI installs RAGBench from GitHub at a pinned commit.

The agent with the extractive answerer (no model), k = 5:

| answerer | in-scope correct | answered | correct when answered | out-of-scope refused |
|---|---|---|---|---|
| extractive | 67% | 80% | 85% | 83% |

For 48 of the 49 in-scope questions (98%), the five retrieved chunks include one from
the labeled section, so most of the gap to 100% is the answerer, which only matches
words.

The agent with a model on OpenRouter's free tier, `nvidia/nemotron-3.5-super-vl:free`
(the default), k = 5, from two runs of the Score a model answerer workflow:
[46047415274](https://github.com/HarshitGadge/grounded-policy-assistant/actions/runs/46047415274)
(commit cc42daa) scored the first 44 questions and
[46050443255](https://github.com/HarshitGadge/grounded-policy-assistant/actions/runs/46050443255)
(commit ae4e878, same code, only the workflow changed) the other 17. The result file is
the second run's `agent-score` artifact. That workflow pins the corpus to eCFR as of
2026-11-01, while the extractive row above used the corpus of its own run, so the
retrieved chunks are not exactly the same:

| answerer | in-scope correct | answered | correct when answered | out-of-scope refused |
|---|---|---|---|---|
| openrouter:nvidia/nemotron-3.5-super-vl:free | 80% (39 of 49) | 80% | 100% | 92% (11 of 12) |

Every answer the model gave cited the labeled section. Of the 10 in-scope questions it
missed, it refused 6 and failed on 4: on those (q18, q20, q25, q34) the reply hit the
4,000-token cap, and they count as wrong. The five retrieved chunks included one from
the labeled section for 44 of the 49 in-scope questions (90%) in these runs.

## Tests

```bash
pytest                  # offline: a fixture shaped like eCFR's XML, in-memory Qdrant
pytest -m live          # against a corpus and index you built (see tests/live)
```

The offline tests use a hashing encoder (`--model hashing-512`), which needs no model
download and only matches shared words, and stand-ins for the Anthropic and OpenRouter
clients, so they need no key. CI runs lint, the tests on Python 3.10 to 3.13, a package install
check, and a live job that builds the default corpus from eCFR, indexes it with the
real model, checks that sample questions retrieve the section that answers them, and
runs the agent with the extractive answerer. If the repository has an
`ANTHROPIC_API_KEY` secret, the live job also asks Claude a few questions and checks
that it cites the right section and refuses out-of-scope questions. An
`OPENROUTER_API_KEY` secret does the same with the OpenRouter model (the
`OPENROUTER_MODEL` repository variable, or the free default), and those checks are
skipped if the free model's daily limit is reached. Without the secrets these checks
are skipped.

## License

MIT
