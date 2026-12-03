"""Search winner persona, for the search loop's single test confirmation (CONTRACT "Only a confirmation is an experiment").
The variant named in VARIANT (search/variants/gen<g>/<id>.py, the best on VALID when search/loop.py stopped) writes the WHOLE
prompt, exactly as search/run_gen.py rendered it for open people at the fake cutoff; model/predictor/llm/predict.py's
write_prompt passes a text that already is a whole prompt through unchanged, so the test question is the searched one.
Only probs-json variants with the default system prompt can be confirmed this way (asserted).
Input: person (unused), history (that person's purchases before the cutoff), data (everyone's history, categories, cutoff).
Output: the prompt text. A variant's prepare() runs once per history table (fit at the fake cutoff, test at the real one)."""
import importlib

VARIANT = "search.variants.gen3.gen3_06_recency_wide_links_others"  # set in the same commit as the confirmation plan
CONTEXT = {}


def variant():
    m = importlib.import_module(VARIANT)
    assert m.FORMAT == "probs-json" and getattr(m, "SYSTEM", None) is None, "only probs-json variants with the default system"
    return m


def write(person, history, data) -> str:
    m, categories, cutoff = variant(), list(data["categories"]), data["cutoff"]
    key = (id(data["history"]), cutoff)
    if hasattr(m, "prepare") and key not in CONTEXT:
        CONTEXT[key] = m.prepare(data["history"].copy(), categories, cutoff)
    return m.write(history.reset_index(drop=True), categories, cutoff, CONTEXT.get(key))
