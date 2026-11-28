"""Command-line interface for Atlas RAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .agent import QueryAgent
from .data import load_corpus, load_questions
from .evaluate import comparison_table, evaluate
from .index import RAGIndex


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atlas-rag",
        description="Agentic retrieval with learned reranking and grounded answers.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build and persist an index")
    build.add_argument("--data", type=Path)
    build.add_argument("--out", type=Path, default=Path("atlas-index"))
    build.add_argument("--components", type=int, default=24)
    build.add_argument("--merges", type=int, default=96)
    build.add_argument("--seed", type=int, default=7)

    query = sub.add_parser("query", help="search or answer a question")
    query.add_argument("text")
    query.add_argument("--index", type=Path)
    query.add_argument("--mode", default="hybrid",
                       choices=["bm25", "dense", "hybrid", "learned", "agent"])
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--json", action="store_true")
    query.add_argument("--show-trace", action="store_true")

    evaluate_command = sub.add_parser("eval", help="run the evaluation harness")
    evaluate_command.add_argument("--index", type=Path)
    evaluate_command.add_argument("--questions", type=Path)
    evaluate_command.add_argument("--json", action="store_true")

    compare = sub.add_parser("compare", help="print a Markdown strategy comparison")
    compare.add_argument("--index", type=Path)
    compare.add_argument("--questions", type=Path)

    sub.add_parser("demo", help="run a grounded answer on an example question")
    return parser


def _index_from(path: Path | None) -> RAGIndex:
    if path is not None and path.exists():
        return RAGIndex.load(path)
    return RAGIndex.build(load_corpus())


def _questions_from(path: Path | None):
    return load_questions(path)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "build":
        documents = load_corpus(args.data)
        index = RAGIndex.build(
            documents,
            n_components=args.components,
            bpe_merges=args.merges,
            seed=args.seed,
        )
        index.save(args.out)
        print(
            f"Built index at {args.out}: {len(index.documents)} documents, "
            f"{index.embedder.dimensions} dimensions, "
            f"{index.tokenizer.vocab_size} BPE tokens"
        )
        return 0

    if args.command == "demo":
        index = RAGIndex.build(load_corpus())
        answer = QueryAgent(index).run("How does reciprocal rank fusion combine ranked lists?")
        print(answer.text)
        print("\nTrace:")
        for step in answer.trace:
            print(f"  {step.kind:<9} {step.detail}")
        return 0

    if args.command == "query":
        index = _index_from(args.index)
        if args.mode == "agent":
            answer = QueryAgent(index).run(args.text)
            if args.json:
                print(
                    json.dumps(
                        {
                            "query": answer.query,
                            "answer": answer.text,
                            "citations": list(answer.citations),
                            "confidence": round(answer.confidence, 4),
                            "coverage": round(answer.coverage, 4),
                            "abstained": answer.abstained,
                            "hops": answer.hops,
                            "trace": [{"kind": s.kind, "detail": s.detail} for s in answer.trace],
                        },
                        indent=2,
                    )
                )
            else:
                print(answer.text)
                if args.show_trace:
                    for step in answer.trace:
                        print(f"  {step.kind:<9} {step.detail}")
            return 1 if answer.abstained else 0

        results = index.search(args.text, top_k=args.top_k, strategy=args.mode)
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "id": item.document.id,
                            "title": item.document.title,
                            "score": round(item.score, 4),
                            "probability": round(item.probability, 4),
                            "bm25": round(item.bm25, 4),
                            "dense": round(item.dense, 4),
                        }
                        for item in results
                    ],
                    indent=2,
                )
            )
        else:
            for position, item in enumerate(results, start=1):
                print(
                    f"{position:>2}. {item.document.id}  {item.score:.3f}  "
                    f"{item.document.title}"
                )
        return 0

    index = _index_from(args.index)
    reports = evaluate(index, _questions_from(args.questions))
    if args.command == "compare":
        print(comparison_table(reports))
    else:
        if args.json:
            print(
                json.dumps(
                    {
                        name: {
                            key: round(value, 4)
                            for key, value in vars(report).items()
                            if key != "strategy"
                        }
                        for name, report in reports.items()
                    },
                    indent=2,
                )
            )
        else:
            print(comparison_table(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
