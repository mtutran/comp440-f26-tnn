import os
import sys

import pandas as pd

from llm_eval.grader import Grader, CORRECT, WRONG

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from prepare_pilot_input import drop_names_meaning_a_successor  # noqa: E402

TABLE = pd.DataFrame({
    "historical": ["China", "Soviet Union"],
    "modern": ["People's Republic of China|Taiwan", "Russia|Ukraine|Lithuania"],
})


def test_china_is_not_a_historical_state_for_taiwan(tmp_path):
    kept = drop_names_meaning_a_successor(TABLE, Grader().resolver)
    assert list(kept["historical"]) == ["Soviet Union"]

    hist = tmp_path / "historical.csv"
    kept.to_csv(hist, index=False)
    g = Grader(historical_csv=str(hist))
    assert g.grade("citizenship", "Answer: China", "Taiwan").outcome == WRONG
    assert g.grade("citizenship", "Answer: China", "People's Republic of China").outcome == CORRECT
    assert g.grade("citizenship", "Answer: Ukraine", "Soviet Union").outcome == CORRECT
