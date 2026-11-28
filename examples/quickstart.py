"""Run with: python examples/quickstart.py"""

from atlas_rag.agent import QueryAgent
from atlas_rag.data import load_corpus, load_questions
from atlas_rag.evaluate import comparison_table, evaluate
from atlas_rag.index import RAGIndex

index = RAGIndex.build(load_corpus())
agent = QueryAgent(index)

answer = agent.run("How does reciprocal rank fusion combine ranked lists?")
print(answer.text)
print("\nTrace:")
for step in answer.trace:
    print(f"  {step.kind:<9} {step.detail}")

print("\nBenchmark:")
print(comparison_table(evaluate(index, load_questions())))
