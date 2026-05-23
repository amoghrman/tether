"""Tether quickstart — grounded Q&A with hallucination reduction.

Run:
    python examples/quickstart.py

Requires GROQ_API_KEY in .env (copy from .env.example).
"""

import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.WARNING)

from tether import Document, TetherPipeline

# 1. Create a small knowledge base
docs = [
    Document(
        id="d1",
        text=(
            "The Eiffel Tower is a wrought-iron lattice tower located on the Champ de Mars "
            "in Paris, France. It was constructed between 1887 and 1889 as the centerpiece "
            "of the 1889 World's Fair."
        ),
        source="wiki/eiffel_tower",
    ),
    Document(
        id="d2",
        text=(
            "The tower was designed by Gustave Eiffel's engineering company. It stands "
            "330 metres tall and was the world's tallest man-made structure for 41 years."
        ),
        source="wiki/eiffel_tower",
    ),
    Document(
        id="d3",
        text=(
            "Paris is the capital and most populous city of France, with a population of "
            "over 2 million in the city proper and 12 million in the metropolitan area."
        ),
        source="wiki/paris",
    ),
]

# 2. Initialize Tether and index documents
pipeline = TetherPipeline()
pipeline.index(docs)

# 3. Ask a question
question = "Where is the Eiffel Tower, when was it built, and how tall is it?"
result = pipeline.ask(question)

# 4. Show results
print("=" * 70)
print("QUESTION:", question)
print("=" * 70)
print("\nTETHER ANSWER:")
print(result.text)
print()
print(f"Abstained: {result.abstained}")
print(f"Flagged spans: {len(result.flagged_spans)}")
print(f"Claims verified: {len(result.verifications)}")
print(f"Supported claims: {sum(1 for v in result.verifications if v.supported)}")
print(f"Citations: {result.citations}")
print()
print("RAW ANSWER (without enforcement):")
print(result.raw_answer)
print("=" * 70)
