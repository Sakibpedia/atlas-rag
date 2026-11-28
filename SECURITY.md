# Security policy

## Scope

Atlas RAG is a local, defensive research tool. It reads text, builds an index
and prints grounded answers. It makes no network calls and requires no API key.

## Data handling

- The bundled corpus and benchmark questions are synthetic and contain no personal data.
- If you index your own documents, the persisted index under `atlas-index/`
  contains their full text in `meta.json`. Treat that directory as sensitive.
- `--json` output includes document titles and scores; avoid pasting it into
  public channels if your corpus is private.

## Reporting a vulnerability

Open an issue with a minimal reproducer for:
- path traversal or unsafe file handling in `build`/`load`,
- crashes or unbounded memory use on crafted documents or queries,
- a grounding bug that presents unsupported text as an evidence-backed answer.

Please do not include private documents in reports.

## Limitations

Retrieval can surface sensitive passages from an indexed corpus. Access control
is the responsibility of the application embedding Atlas RAG. Abstention reduces
confident guessing but is not a guarantee of correctness.
