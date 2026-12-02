# Evaluation

## Running it

```powershell
rag-recall eval --answers --output var/eval.json
```

The command indexes `data/corpus` into a temporary directory, so your own index is untouched.
The last recorded run with the default models is in [eval-results.json](eval-results.json).

## Case format

One JSON object per line in `data/eval/golden.jsonl`:

```json
{"question": "What is the nightly hotel limit in Singapore?",
 "relevant": ["expenses.md#Flights and hotels"], "expect": ["250"]}
```

An empty `relevant` list marks a question the corpus cannot answer.

## Metrics

| Metric | Meaning |
|---|---|
| recall@k, MRR, nDCG@k | Whether and how high the labelled section is retrieved |
| answer_accuracy | The answer contains one of the expected strings |
| citation_hit_rate | A cited source is the labelled section |
| groundedness | Share of answer sentences whose wording appears in the cited sources |
| abstention_accuracy | Unanswerable questions that were refused |

`answer_accuracy` is a string check. It is cheap and repeatable, and it can accept a wrong
answer that happens to contain the string, especially for yes/no questions.

## Known weak spots

- The 3B model sometimes refuses although the right section was retrieved. In the recorded run
  this happened for the notice-period question. Which question fails can change between runs
  and with small prompt edits.
- Thresholds were tuned on these questions. Measure on your own labelled set before relying on
  the abstention behaviour.

## CI gate

CI runs without model downloads, using the hashing embedder and lexical reranker, and fails if
recall@5 of the full configuration drops below 0.8.
