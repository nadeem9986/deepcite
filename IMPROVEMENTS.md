# Improvements log (mistake, cause, check before shipping)

| Mistake | Cause | Check |
|---|---|---|
| Real citations flagged as invented | gpt-oss writes 【url】; URL regex swallowed the bracket | test with full-width brackets; run a real model before shipping |
| Injected note made the model refuse and lose the real answer | prompt-only defence | filter order-like sentences from sources; test with an injected note |
| No local hits on a 2-file notes folder | BM25 idf is zero or negative on tiny corpora | require a shared word instead of score > 0 |
| Test used a goal that shared no words with the notes | sloppy fixture | assert on hits, not only on no crash |
