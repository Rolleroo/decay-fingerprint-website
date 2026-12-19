"""Result-table builders in the UI (no Streamlit session needed)."""

import pytest
import radioactivedecay as rd

from app import ui
from app.conversions import canonicalize
from app.parsing import parse_paste
from app.reverse import reconstruct_from_entries

YEAR_S = 86400.0 * 365.25


def test_fraction_mode_forward_check_shows_the_pasted_fraction_type():
    # Review 2026-12-19: the self-check table showed atom shares labelled as
    # "fraction of total" (Am-241 at 0.91 when 0.25 activity fraction was
    # pasted). It must echo the user's own activity fractions.
    today = rd.Inventory({"Pu-241": 0.9, "Am-241": 0.1}, "Bq").decay(20, "y").activities("Bq")
    total = today["Pu-241"] + today["Am-241"]
    pasted = {n: float(today[n] / total) for n in ("Pu-241", "Am-241")}
    entries = parse_paste("\n".join(f"{n}, {v!r}" for n, v in pasted.items())).entries
    canon = canonicalize(entries, "activity fraction")
    result = reconstruct_from_entries(entries, canon, 20 * YEAR_S, n_trials=2_000, seed=1)

    table = ui._reverse_forward_check_table(canon, result)
    measured_col = next(c for c in table.columns if c.startswith("Measured today"))
    shown = dict(zip(table["Nuclide"], table[measured_col].astype(float)))
    for nuclide, value in pasted.items():
        assert shown[nuclide] == pytest.approx(value, rel=1e-3)
