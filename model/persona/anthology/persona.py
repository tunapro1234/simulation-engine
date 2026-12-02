"""Anthology-style persona: a story in the person's own voice, written as the answer to an interview question (Moon et al. 2024).
Input: person (survey row; the sentences come from the argyle method), history (that person's purchases). Output: "Question: ... Answer: ..."
text. The paper's stories are written by an LLM and not tied to a person; here the story is built from the person's real data, no LLM."""
from model.persona.argyle.persona import sentences

QUESTION = "Tell me about yourself and how you shop on Amazon."
CLOSING = ("You are the person who gave this answer. In everything that follows, stay in character and decide exactly as "
           "this person would.")


def shopping(history) -> list:
    if len(history) == 0:
        return ["I have not bought anything on Amazon so far."]
    months = max((history["date"].max() - history["date"].min()).days / 30.4, 1)
    most = history["category"].value_counts().head(3).index
    recent = history.dropna(subset=["category"]).sort_values("date").tail(3)["category"].iloc[::-1]
    return [f"Over {months:.0f} months I bought {len(history)} items on Amazon, about {len(history) / months:.1f} a month,"
            f" and spent around ${(history['price'] * history.get('quantity', 1)).sum():,.0f}.",
            f"What I buy most is {', '.join(most)}.",
            f"Most recently I ordered {', '.join(dict.fromkeys(recent))}."]


def write(person, history, data=None) -> str:
    return f"Question: {QUESTION}\n\nAnswer: {' '.join(sentences(person) + shopping(history))}\n\n{CLOSING}"
