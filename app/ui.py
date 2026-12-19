"""Streamlit front end. All physics/parsing/conversion logic lives in
parsing.py, conversions.py, engine.py, reverse.py, age_solve.py, plus the
ingest.py / dates.py helpers -- this module only wires widgets to those
modules and renders the results.

Four tabs share one interface style (paste OR upload a fingerprint, pick a
unit; give a time as an interval OR a pair of dates):

- Forward decay: single time point; table of the decayed composition.
- Reverse (Mode B): known age; reconstruct the t=0 composition with Monte
  Carlo uncertainty, conditioning/assumption flags, and the default-on
  forward-check overlay.
- Age (Mode A): known t=0 composition; solve for the age by weighted
  least squares against the forward engine (docs/mode-a-addendum.md).
- Compatibility check: assumed t=0 composition AND assumed age both fixed;
  a zero-free-parameter goodness-of-fit test of the measurement against the
  forward prediction (age_solve.check_compatibility), plus a scale-free
  ratio/pattern score.

Shared input conveniences (added 2026-07-03): CSV/XLSX upload alongside the
paste box (app.ingest), date-mode time entry (app.dates), a coverage-factor
selector for the uncertainty convention (1σ/2σ/95%), and CSV/JSON download
buttons on every results table.
"""

from __future__ import annotations

import io
import math
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from app.age_solve import (
    age_readable,
    check_compatibility_from_entries,
    solve_age_from_entries,
)
from app.conversions import UNIT_GROUPS, ValidationError, canonicalize, scale_to_display
from app.dates import DateError, date_from_age, forward_interval_seconds
from app.engine import (
    audit_conservation,
    filter_nuclides_by_half_life,
    half_life_readable,
    run_time_series,
)
from app.ingest import IngestError, paste_text_from_upload
from app.parsing import parse_paste
from app.version import version_markdown
from app.reverse import LOD_NOTE, atoms_to_display, reconstruct_from_entries

# Reverse-mode material-history choice (reverse.GAP_MODES), first = default.
GAP_MODE_LABELS: dict[str, str] = {
    "In balance with the nuclide above (natural or undisturbed material)": "equilibrium",
    "Absent (chemically separated or freshly made material)": "absent",
}

TIME_UNIT_TO_SECONDS = {
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "months": 86400.0 * 365.25 / 12,
    "years": 86400.0 * 365.25,
}

# Coverage factor of user-supplied uncertainties (see sigma_atoms_from_entries).
# Lab certificates quote at varying k; picking the right one keeps the MC
# intervals correctly scaled. The default seed uncertainty is always 1-sigma.
SIGMA_CONVENTIONS: dict[str, float] = {
    "1σ / standard uncertainty (68%)": 1.0,
    "2σ (95%)": 2.0,
    "95% confidence (k = 1.96)": 1.96,
    "3σ (99.7%)": 3.0,
}

UPLOAD_TYPES = ["csv", "tsv", "txt", "dat", "xlsx", "xlsm", "xls"]

PLACEHOLDER_PASTE = "Cs-137, 3.7e9\nCo-60, 1.2e8\nSr-90, 5.0e7\nMo-99, 2.0e6"
PLACEHOLDER_PASTE_REVERSE = "Cs-137, 3.7e9, 5%\nSr-90, 5.0e7 ± 2e6\nAm-241, 3.1e5"


# A minimal example used both as the on-screen format illustration and as the
# downloadable template. Third row shows the uncertainty column is optional.
_TEMPLATE_ROWS = [
    ("Cs-137", "3.7e9", "5%"),
    ("Co-60", "1.2e8", "2%"),
    ("Sr-90", "5.0e7", ""),
]


def _template_frame() -> pd.DataFrame:
    return pd.DataFrame(_TEMPLATE_ROWS, columns=["Nuclide", "Value", "Uncertainty"])


def _format_help(key_prefix: str) -> None:
    """The 'what should my file look like' guidance shown before upload, with
    downloadable CSV/XLSX templates. Shared by every input box."""
    with st.expander("Accepted input format (paste or file)"):
        st.markdown(
            "- **One nuclide per row.**\n"
            "- **Nuclide** — `Cs-137`, `Cs137`, or `137Cs` all work; metastable "
            "states like `Tc-99m` are kept.\n"
            "- **Value** — the amount, in the unit you pick below.\n"
            "- **Uncertainty** *(optional)* — absolute in the same unit (`1e8`) or "
            "relative with a percent sign (`5%`).\n"
            "- **Files (CSV / TSV / XLSX)** — the nuclide, value, and uncertainty "
            "columns are found by their headers, so **a header row is required**; "
            "any instrument metadata rows *above* the header are skipped. Non-UTF-8 "
            "encodings, `;` delimiters, and decimal commas are handled automatically. "
            "A `%` in the uncertainty column's header marks that whole column relative."
        )
        st.dataframe(_template_frame(), use_container_width=True, hide_index=True)
        tmpl = _template_frame()
        c1, c2 = st.columns(2)
        c1.download_button(
            "Template CSV",
            tmpl.to_csv(index=False).encode("utf-8"),
            file_name="fingerprint_template.csv",
            mime="text/csv",
            key=f"{key_prefix}_tmpl_csv",
        )
        buf = io.BytesIO()
        tmpl.to_excel(buf, index=False)
        c2.download_button(
            "Template XLSX",
            buf.getvalue(),
            file_name="fingerprint_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{key_prefix}_tmpl_xlsx",
        )


def _input_text(
    key_prefix: str, label: str, placeholder: str, height: int, help_text: str | None = None
) -> str:
    """A paste box plus an optional CSV/XLSX uploader. When a file is present
    it is converted to the same paste text (via app.ingest) and used instead
    of the box, with the auto-detected column mapping shown so the choice is
    never silent. Falls back to the paste box on any read error."""
    paste_text = st.text_area(
        label, height=height, placeholder=placeholder, key=f"{key_prefix}_paste", help=help_text
    )
    uploaded = st.file_uploader(
        "…or upload a results table (CSV / XLSX)",
        type=UPLOAD_TYPES,
        key=f"{key_prefix}_file",
        help=(
            "Gamma-spec / spreadsheet exports: the nuclide, value, and optional "
            "uncertainty columns are auto-detected. Non-UTF-8 encodings, ';' "
            "delimiters, decimal commas, and metadata preamble rows are handled."
        ),
    )
    _format_help(key_prefix)
    if uploaded is not None:
        try:
            text, mapping = paste_text_from_upload(uploaded.name, uploaded.getvalue())
        except IngestError as exc:
            st.error(f"Could not read {uploaded.name}: {exc}")
            return paste_text
        unc = mapping.uncertainty or "—"
        pct = " (as %)" if mapping.uncertainty_is_percent else ""
        st.caption(
            f"📄 Using **{uploaded.name}** — detected columns: nuclide = **{mapping.nuclide}**, "
            f"value = **{mapping.value}**, uncertainty = **{unc}**{pct}. Remove the file to use "
            f"the paste box instead."
        )
        return text
    return paste_text


def _sigma_convention_selector(key_prefix: str) -> float:
    label = st.selectbox(
        "Uncertainties are quoted at",
        list(SIGMA_CONVENTIONS),
        index=0,
        key=f"{key_prefix}_sigma_conv",
        help=(
            "Coverage factor of the pasted/uploaded uncertainties. Lab certificates "
            "often quote 2σ or 95% (k ≈ 2); selecting the right one keeps the Monte "
            "Carlo intervals correctly scaled. The default seed uncertainty is always 1σ."
        ),
    )
    return SIGMA_CONVENTIONS[label]


# A cell whose text begins with one of these can be interpreted as a formula
# when a CSV is opened in Excel/Sheets (CSV injection). Some result cells
# legitimately start with '+'/'-' (e.g. a "+5.00%" mismatch), so neutralise
# on export by prefixing a single quote rather than dropping the character.
_CSV_INJECTION_LEADERS = ("=", "+", "-", "@", "\t", "\r", "\n")


def _csv_safe(df: pd.DataFrame) -> pd.DataFrame:
    def clean(x):
        if isinstance(x, str) and x[:1] in _CSV_INJECTION_LEADERS:
            return "'" + x
        return x

    return df.map(clean)


def _download_buttons(df: pd.DataFrame, basename: str, key_prefix: str) -> None:
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download CSV",
        _csv_safe(df).to_csv(index=False).encode("utf-8"),
        file_name=f"{basename}.csv",
        mime="text/csv",
        key=f"{key_prefix}_dl_csv",
    )
    c2.download_button(
        "Download JSON",
        df.to_json(orient="records", indent=2).encode("utf-8"),
        file_name=f"{basename}.json",
        mime="application/json",
        key=f"{key_prefix}_dl_json",
    )


def _interval_input(
    key_prefix: str,
    *,
    elapsed_label: str,
    reference_label: str,
    target_label: str,
    default_unit_index: int = list(TIME_UNIT_TO_SECONDS).index("years"),
) -> tuple[float | None, str, str | None]:
    """Render either an elapsed-interval input or a by-dates input and return
    (seconds, human label, error message). Professionals work from reference
    dates; the elapsed path is the original behaviour. Returns seconds=None
    with an error message when the two dates are the wrong way round."""
    mode = st.radio(
        "Specify time as", ["Elapsed interval", "By date"], horizontal=True, key=f"{key_prefix}_timemode"
    )
    if mode == "Elapsed interval":
        c1, c2 = st.columns(2)
        with c1:
            value = st.number_input(elapsed_label, min_value=0.0, value=1.0, key=f"{key_prefix}_tv")
        with c2:
            unit = st.selectbox(
                "Time unit", list(TIME_UNIT_TO_SECONDS), index=default_unit_index, key=f"{key_prefix}_tu"
            )
        return value * TIME_UNIT_TO_SECONDS[unit], f"{value:g} {unit}", None

    c1, c2 = st.columns(2)
    with c1:
        ref = st.date_input(
            reference_label, value=date.today() - timedelta(days=365), key=f"{key_prefix}_refdate", format="YYYY-MM-DD"
        )
    with c2:
        tgt = st.date_input(target_label, value=date.today(), key=f"{key_prefix}_tgtdate", format="YYYY-MM-DD")
    try:
        seconds = forward_interval_seconds(ref, tgt, what=target_label.lower())
    except DateError as exc:
        return None, "", str(exc)
    return seconds, f"{ref.isoformat()} → {tgt.isoformat()}", None


def _base_unit_and_series(kind: str, library_unit: str, result):
    """Map a CanonResult kind to the engine's base series + base unit string."""
    if kind in ("activity", "specific_activity"):
        return result.activities_bq, "Bq"
    if kind == "mass":
        return result.masses_g, "g"
    if kind == "amount":
        if library_unit == "num":
            return result.atoms, "num"
        return result.moles_mol, "mol"
    return result.fractions, "fraction"


def _quantity_column_label(canon) -> str:
    if canon.kind in ("activity", "specific_activity"):
        return f"Activity ({canon.display_unit})"
    if canon.kind == "mass":
        return f"Mass ({canon.display_unit})"
    if canon.kind == "amount":
        return f"Amount ({canon.display_unit})"
    return "Percent (%)" if canon.frac_as_percent else "Fraction"


def _results_table(canon, result, nuclides: list[str] | None = None) -> pd.DataFrame:
    """Build the fingerprint table from the *last* step of a TimeSeriesResult.

    The forward tab decays across ``[0.0, target]`` (a t=0 baseline plus the
    requested time) so the conservation audit has something to check; the
    displayed composition is always the last step. ``nuclides`` restricts
    which rows appear (e.g. after a half-life filter); defaults to every
    nuclide present (inputs and progeny).
    """
    base_series, base_unit = _base_unit_and_series(canon.kind, canon.library_unit, result)
    display_unit_for_scaling = "Bq" if canon.kind == "specific_activity" else canon.display_unit
    quantity_label = _quantity_column_label(canon)

    rows = []
    for nuclide in nuclides if nuclides is not None else result.nuclides:
        raw_value = base_series[nuclide][-1]
        value = raw_value if canon.kind.startswith("fraction") else scale_to_display(
            raw_value, base_unit, display_unit_for_scaling
        )
        rows.append(
            {
                "Nuclide": nuclide,
                "Half-life": half_life_readable(nuclide),
                quantity_label: value,
            }
        )

    df = pd.DataFrame(rows, columns=["Nuclide", "Half-life", quantity_label])
    return df.sort_values(quantity_label, ascending=False).reset_index(drop=True)


def _unit_picker(key_prefix: str) -> tuple[str, bool]:
    """The shared unit dropdown (same unit set and conversion module for
    forward and reverse, reverse spec Sec 4: one source of truth for units)."""
    group_names = [g for g, _ in UNIT_GROUPS]
    group_choice = st.selectbox("Unit group", group_names, key=f"{key_prefix}_group")
    units_in_group = dict(UNIT_GROUPS)[group_choice]
    unit_choice = st.selectbox("Unit", units_in_group, key=f"{key_prefix}_unit")

    frac_as_percent = False
    if group_choice == "Relative":
        frac_as_percent = (
            st.radio(
                "Enter values as",
                ["Fraction (0-1)", "Percent (0-100)"],
                horizontal=True,
                key=f"{key_prefix}_frac",
            )
            == "Percent (0-100)"
        )
    return unit_choice, frac_as_percent


def _show_parse_errors(parse_result) -> None:
    st.error("Fix the following before running:")
    for e in parse_result.errors:
        st.text(f"Line {e.line_no}: {e.raw!r} -- {e.message}")


# Distinct accent colour per tab so it's obvious which one you're on.
TAB_COLOURS = {"fwd": "#2b6777", "rev": "#8a5a2b", "age": "#4a4a7a", "cmp": "#7a3b5a"}


def _panel_header(colour_key: str, label: str) -> None:
    colour = TAB_COLOURS[colour_key]
    st.markdown(
        f'<div style="background:{colour};color:#fff;padding:5px 12px;border-radius:6px;'
        f'font-weight:600;font-size:0.9rem;letter-spacing:0.03em;margin-bottom:0.6rem;">'
        f"{label}</div>",
        unsafe_allow_html=True,
    )


def _beta_note(what: str) -> None:
    st.info(
        f"🧪 **Beta — read the flags, not just the numbers.** {what} It's accurate "
        "for clean, directly-measured inputs, but can be over-cautious on unusual "
        "ones. Enter only the nuclides you actually measured — not a full list of "
        "decay products — and trust the reliability flags and the self-check."
    )


def _forward_tab() -> None:
    st.caption(
        "Start with a mixture of nuclides and see what it becomes after a chosen "
        "time — including the decay products that build up along the way."
    )
    with st.container(border=True):
        _panel_header("fwd", "FORWARD DECAY")
        st.subheader("Input")
        paste_text = _input_text(
            "fwd",
            "Paste 'nuclide, value' lines (one per line)",
            PLACEHOLDER_PASTE,
            height=200,
        )
        unit_choice, frac_as_percent = _unit_picker("fwd")
        target_time_s, time_label, time_error = _interval_input(
            "fwd",
            elapsed_label="Decay to",
            reference_label="Reference date (of the pasted values)",
            target_label="Decay to date",
        )
        run = st.button("Decay", type="primary", key="fwd_run", use_container_width=True)

    # st.button() only returns True on the single rerun triggered by the
    # click itself -- every subsequent rerun (e.g. from a later widget
    # interaction) sees run=False. Stash the computed result in
    # session_state so the table stays in place across those reruns.
    if run:
        if time_error:
            st.error(time_error)
        parse_result = parse_paste(paste_text)
        if parse_result.errors:
            _show_parse_errors(parse_result)

        if not parse_result.entries:
            if not parse_result.errors:
                st.info("Paste at least one 'nuclide, value' line.")
        elif time_error is None:
            try:
                canon = canonicalize(
                    parse_result.entries, unit_choice, frac_as_percent=frac_as_percent
                )
            except ValidationError as exc:
                st.error(str(exc))
                canon = None

            if canon is not None:
                st.session_state["canon"] = canon
                st.session_state["target_time_s"] = target_time_s
                st.session_state["fwd_time_label"] = time_label
                # Include a t=0 baseline so the Layer-3 conservation audit
                # can check atom conservation; the table shows the last step.
                st.session_state["result"] = run_time_series(canon, [0.0, target_time_s])

    if "result" not in st.session_state:
        return

    canon = st.session_state["canon"]
    result = st.session_state["result"]

    st.divider()
    st.subheader(f"Results — fingerprint after {st.session_state.get('fwd_time_label', '')}")

    apply_filter = st.checkbox("Filter out short-lived nuclides", value=False)
    if apply_filter:
        filter_col, filter_unit_col = st.columns(2)
        with filter_col:
            filter_value = st.number_input("Hide half-life below", min_value=0.0, value=3.0)
        with filter_unit_col:
            filter_unit = st.selectbox(
                "Filter unit",
                list(TIME_UNIT_TO_SECONDS),
                index=list(TIME_UNIT_TO_SECONDS).index("months"),
                key="filter_unit",
            )
        filter_threshold_s = filter_value * TIME_UNIT_TO_SECONDS[filter_unit]
        # include_stable=False: when the filter is actually engaged, stable
        # end-products are cut too, not just short-lived ones.
        kept_nuclides = filter_nuclides_by_half_life(
            result, filter_threshold_s, direction="above", include_stable=False
        )
    else:
        kept_nuclides = result.nuclides

    breaches = audit_conservation(result)
    if breaches:
        st.error(
            "**Conservation self-audit failed** — the result violates a law that "
            "must always hold, so it is likely wrong. Please report this input:\n\n"
            + "\n".join(f"- {b}" for b in breaches)
        )

    table = _results_table(canon, result, kept_nuclides)
    quantity_col = table.columns[-1]  # the numeric quantity column
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={quantity_col: st.column_config.NumberColumn(format="%.4g")},
    )
    _download_buttons(table, "forward_fingerprint", "fwd")

    with st.expander("Copy table for Excel"):
        st.caption("Click the copy icon in the corner, then paste directly into a spreadsheet.")
        st.code(_csv_safe(table).to_csv(sep="\t", index=False), language=None)


CONDITIONING_BADGE = {"pass": "✅ pass", "marginal": "⚠️ marginal", "fail": "❌ fail"}


def _fmt(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    return f"{value:.4g}"


def _reverse_display_scale(canon, rows) -> float:
    """For the three fraction kinds the reconstruction is renormalized so
    the t=0 composition sums to 1 (or 100) -- the coherence rule of reverse
    spec Sec 4 output 6. Absolute kinds pass through unscaled."""
    if not canon.kind.startswith("fraction_"):
        return 1.0
    total = sum(
        atoms_to_display(r.nuclide, r.median_atoms, canon)
        for r in rows
        if math.isfinite(r.median_atoms) and r.median_atoms > 0
    )
    if total <= 0:
        return 1.0
    return (100.0 if canon.frac_as_percent else 1.0) / total


def _reverse_results_table(canon, result) -> pd.DataFrame:
    scale = _reverse_display_scale(canon, result.rows)
    quantity_label = f"Original {_quantity_column_label(canon)}"

    rows = []
    for r in result.rows:
        median = atoms_to_display(r.nuclide, r.median_atoms, canon) * scale
        lo = atoms_to_display(r.nuclide, r.lo_atoms, canon) * scale
        hi = atoms_to_display(r.nuclide, r.hi_atoms, canon) * scale

        if r.chain_tainted and r.conditioning != "fail":
            reliability = "❌ unreliable (chain member flagged)"
        elif r.conditioning == "fail":
            reliability = "❌ unreliable"
        else:
            reliability = "✅ ok"

        if r.assumed:
            assumption = f"⚠️ not measured: {r.assumption_note}"
        elif r.assumption_dependent:
            assumption = f"⚠️ depends on: {r.assumption_note}"
        else:
            assumption = ""

        conditioning = CONDITIONING_BADGE[r.conditioning]
        if r.conditioning_note:
            conditioning += f" ({r.conditioning_note})"

        rows.append(
            {
                "Nuclide": r.nuclide,
                "Half-life": half_life_readable(r.nuclide),
                quantity_label: _fmt(median),
                "95% interval": f"{_fmt(lo)} – {_fmt(hi)}",
                "Half-lives back": f"{r.half_lives_back:.3g}",
                "Confidence": conditioning,
                "Reliability": reliability,
                "Assumptions": assumption,
            }
        )
    return pd.DataFrame(rows)


def _reverse_forward_check_table(canon, result) -> pd.DataFrame:
    is_fraction = canon.kind.startswith("fraction_")
    # For fraction kinds atoms_to_display returns the matching base quantity
    # (Bq, g or mol), so shares are taken in the same quantity the user
    # pasted (activity / mass / mole fraction) -- not as atom shares, which
    # showed e.g. Am-241 at 0.91 when 0.25 was pasted (review 2026-12-19).
    measured_total = (
        sum(atoms_to_display(r.nuclide, r.measured_atoms, canon) for r in result.forward_check)
        or 1.0
    )

    def display(nuclide: str, atoms: float) -> float:
        if is_fraction:
            share = atoms_to_display(nuclide, atoms, canon) / measured_total
            return share * (100.0 if canon.frac_as_percent else 1.0)
        return atoms_to_display(nuclide, atoms, canon)

    unit_label = (
        ("Percent of total" if canon.frac_as_percent else "Fraction of total")
        if is_fraction
        else _quantity_column_label(canon)
    )
    rows = []
    for row in result.forward_check:
        rows.append(
            {
                "Nuclide": row.nuclide,
                f"Measured today ({unit_label})": _fmt(display(row.nuclide, row.measured_atoms)),
                f"Reconstruction decayed forward ({unit_label})": _fmt(display(row.nuclide, row.modeled_atoms)),
                "Mismatch": (
                    f"{row.rel_diff:+.2%}"
                    if math.isfinite(row.rel_diff)
                    else "∞ (measured 0, but the reconstruction regrows it)"
                ),
            }
        )
    return pd.DataFrame(rows)


def _reverse_tab() -> None:
    st.caption(
        "You measured a sample **today** and you know **how old it is**. This works "
        "out what it was made from originally, by running the decay backwards."
    )
    _beta_note("Reconstructing the original composition runs decay in reverse.")

    with st.container(border=True):
        _panel_header("rev", "RECONSTRUCT ORIGINAL")
        st.subheader("Input")
        paste_text = _input_text(
            "rev",
            "Paste 'nuclide, value[, uncertainty]' lines (one per line)",
            PLACEHOLDER_PASTE_REVERSE,
            height=200,
            help_text=(
                "The uncertainty column is optional: absolute in the same unit "
                "('Cs-137, 3.7e9, 1e8' or '3.7e9 ± 1e8') or relative ('3.7e9, 5%'). "
                "Lines without one get the default from Advanced options."
            ),
        )
        st.caption(
            "⚠️ **Limit-of-detection values:** a below-detection result is an upper "
            "bound, not a measurement. Reconstructions that include one (as the limit or "
            "as zero) should be used with caution — leave such nuclides out where you can."
        )
        unit_choice, frac_as_percent = _unit_picker("rev")
        age_s, age_label, age_error = _interval_input(
            "rev",
            elapsed_label="Known age",
            reference_label="Origin / manufacture date",
            target_label="Measurement date",
        )
        with st.expander("Advanced (Monte Carlo settings)"):
            n_trials = int(
                st.number_input(
                    "Monte Carlo trials",
                    min_value=1_000,
                    max_value=500_000,
                    value=100_000,
                    step=1_000,
                    help="10⁵–10⁶ trials is the DQPB-recommended range; 10⁵ runs in seconds.",
                )
            )
            default_sigma_pct = st.number_input(
                "Default uncertainty for lines without one (%, 1σ, as a fraction of the value)",
                min_value=0.0,
                max_value=100.0,
                value=5.0,
                help=(
                    "Used only for lines where you didn't give an uncertainty. It's a "
                    "relative 1-sigma value: 5 means ±5% of that line's value. Give real "
                    "per-line uncertainties for a trustworthy interval."
                ),
            )
            coverage_k = _sigma_convention_selector("rev")
        gap_label = st.radio(
            "Unmeasured nuclides between two you measured were originally…",
            list(GAP_MODE_LABELS),
            index=0,
            key="rev_gap_mode",
            help=(
                "Only matters when you measured a nuclide and one of its descendants "
                "but not the ones in between (e.g. U-238 and Ra-226 without U-234 and "
                "Th-230). Natural or undisturbed material is normally in balance; "
                "chemically separated or freshly made material starts with them absent. "
                "Getting this wrong can make the results badly wrong, so pick what you "
                "know of the sample's history."
            ),
        )
        gap_mode = GAP_MODE_LABELS[gap_label]
        closed_system = st.checkbox(
            "I understand these results assume a **closed system**: nothing was added to or "
            "removed from the sample over the stated age except by radioactive decay. "
            "The tool cannot detect open-system behaviour.",
            key="rev_closed",
        )
        run = st.button(
            "Reconstruct original", type="primary", disabled=not closed_system,
            key="rev_run", use_container_width=True,
        )
        if not closed_system:
            st.caption("Acknowledge the closed-system assumption to enable reconstruction.")

    if run:
        parse_result = parse_paste(paste_text)
        if parse_result.errors:
            _show_parse_errors(parse_result)

        if age_error:
            st.error(age_error)
        elif age_s is None or age_s <= 0:
            st.error("The known age must be greater than zero.")
        elif not parse_result.entries:
            if not parse_result.errors:
                st.info("Paste at least one 'nuclide, value' line.")
        else:
            try:
                canon = canonicalize(
                    parse_result.entries, unit_choice, frac_as_percent=frac_as_percent
                )
            except ValidationError as exc:
                st.error(str(exc))
                canon = None

            if canon is not None:
                with st.spinner("Back-solving with Monte Carlo uncertainty..."):
                    rev_result = reconstruct_from_entries(
                        parse_result.entries,
                        canon,
                        age_s,
                        default_rel_sigma=default_sigma_pct / 100.0,
                        n_trials=n_trials,
                        coverage_k=coverage_k,
                        gap_mode=gap_mode,
                    )
                st.session_state["rev_canon"] = canon
                st.session_state["rev_result"] = rev_result
                st.session_state["rev_age_label"] = age_label

    if "rev_result" not in st.session_state:
        return

    canon = st.session_state["rev_canon"]
    result = st.session_state["rev_result"]

    st.divider()
    st.subheader(f"Results — original composition, {st.session_state['rev_age_label']} earlier")

    # Self-check verdict first: it overrides everything else.
    if result.forward_check_ok:
        st.success(
            "Self-check passed: decaying this reconstructed original composition "
            "forward again reproduces what you measured today."
        )
    else:
        st.error(
            "Self-check FAILED: this reconstruction does not reproduce your "
            "measured values when decayed forward again. Treat every value below "
            "as unreliable."
        )

    # Genuine warnings (bad reconstruction, gates, assumption flags) stay
    # prominent above the result; the routine closed-system caveat is a
    # footnote shown after it, so the result reads first.
    footnotes: list[str] = []
    for w in result.warnings:
        if "closed system" in w:
            footnotes.append(w)
        elif "Negative original amounts" in w or "Self-check failed" in w:
            st.error(w)
        elif w == LOD_NOTE:
            st.info(w)
        else:
            st.warning(w)

    table = _reverse_results_table(canon, result)
    if table.empty:
        st.info("Nothing to reconstruct (no radioactive nuclides in the input).")
        return
    st.dataframe(table, use_container_width=True, hide_index=True)
    _download_buttons(table, "reconstructed_t0", "rev")

    footnotes.insert(
        0,
        (
            f"{result.n_trials:,} Monte Carlo trials; values are medians with 95% intervals."
            if result.n_trials
            else "All uncertainties are zero — a single exact back-solve, no Monte Carlo spread."
        )
        + " 'Confidence' shows how firmly each amount is fixed this far back — small "
        "measurement errors grow the further back in time you reconstruct. It is a "
        "separate question from 'Assumptions': good confidence never means the value is "
        "certain, only that it is well pinned down by the numbers you gave.",
    )
    if result.excluded_stable:
        footnotes.append(
            "Excluded stable nuclides (they don't decay, so they carry no timing "
            f"information and can't be traced back): {', '.join(result.excluded_stable)}"
        )
    if result.pruned:
        footnotes.append(
            "Skipped short-lived intermediates (half-life negligible next to the age, so "
            f"they'd have long since decayed; decay *through* them is still modelled): "
            f"{', '.join(result.pruned)}"
        )
    for note in footnotes:
        st.caption(note)

    with st.expander("Self-check detail (measured today vs decayed-forward reconstruction)", expanded=not result.forward_check_ok):
        st.caption(
            "The reconstructed original composition decayed forward by the known age, "
            "compared with what you measured today. A mismatch means the result is suspect."
        )
        st.dataframe(_reverse_forward_check_table(canon, result), use_container_width=True, hide_index=True)

    with st.expander("Copy table for Excel"):
        st.caption("Click the copy icon in the corner, then paste directly into a spreadsheet.")
        st.code(_csv_safe(table).to_csv(sep="\t", index=False), language=None)


def _age_results_table(canon_today, result) -> pd.DataFrame:
    unit_label = _quantity_column_label(canon_today)
    rows = []
    for r in result.residuals:
        rows.append(
            {
                "Nuclide": r.nuclide,
                "Half-life": half_life_readable(r.nuclide),
                f"Measured today ({unit_label})": _fmt(atoms_to_display(r.nuclide, r.measured_atoms, canon_today)),
                f"Modeled at the solved age ({unit_label})": _fmt(atoms_to_display(r.nuclide, r.modeled_atoms, canon_today)),
                "Mismatch": (
                    f"{r.mismatch_rel:+.2%} ({r.mismatch_sigma:+.1f}σ)"
                    if math.isfinite(r.mismatch_rel)
                    else "∞ (measured 0)"
                ),
                "Constrains the age": "✅ yes" if r.informative else "— no",
            }
        )
    return pd.DataFrame(rows)


def _age_tab() -> None:
    st.caption(
        "You know what a sample was **made from** and what it measures **today**. "
        "This works out how old it is. You need **both** compositions for this."
    )
    _beta_note("Working out an age from two compositions is a fit, not a lookup.")

    with st.container(border=True):
        _panel_header("age", "FIND THE AGE")
        st.subheader("Original composition (when the sample was made)")
        t0_text = _input_text(
            "age_t0",
            "Paste 'nuclide, value[, uncertainty]' — lines without an uncertainty are treated as exact",
            "Pu-241, 1.0e15\nAm-241, 2.0e13",
            height=150,
        )
        t0_unit, _ = _unit_picker("age_t0")

        st.subheader("Measured composition today")
        today_text = _input_text(
            "age_today",
            "Paste 'nuclide, value[, uncertainty]' — lines without one get the default uncertainty",
            "Pu-241, 2.9e14, 3%\nAm-241, 6.8e14 ± 3e13",
            height=150,
        )
        today_unit, _ = _unit_picker("age_today")

        measurement_date = None
        if st.checkbox(
            "I have a measurement date (show the implied origin/production date)",
            key="age_use_date",
        ):
            measurement_date = st.date_input(
                "Measurement date", value=date.today(), key="age_meas_date", format="YYYY-MM-DD"
            )

        with st.expander("Advanced (Monte Carlo settings)"):
            n_trials = int(
                st.number_input(
                    "Monte Carlo trials",
                    min_value=1_000,
                    max_value=200_000,
                    value=20_000,
                    step=1_000,
                    key="age_trials",
                    help="Each trial re-solves the age, so the default is lower than reverse mode's.",
                )
            )
            default_sigma_pct = st.number_input(
                "Default uncertainty for today-lines without one (%, 1σ, as a fraction of the value)",
                min_value=0.0,
                max_value=100.0,
                value=5.0,
                key="age_sigma",
                help=(
                    "Used only for today-lines where you didn't give an uncertainty. "
                    "Relative 1-sigma: 5 means ±5% of the value."
                ),
            )
            coverage_k = _sigma_convention_selector("age")

        closed_system = st.checkbox(
            "I understand the solved age assumes a **closed system** and that the "
            "**original composition** is complete for every measured chain.",
            key="age_closed",
        )
        run = st.button(
            "Solve for age", type="primary", disabled=not closed_system,
            key="age_run", use_container_width=True,
        )
        if not closed_system:
            st.caption("Acknowledge the assumptions to enable the solve.")

    if run:
        parse_t0 = parse_paste(t0_text)
        parse_today = parse_paste(today_text)
        ok = True
        for label, parsed in [("original", parse_t0), ("today", parse_today)]:
            if parsed.errors:
                st.error(f"Fix the following in the {label} paste:")
                for e in parsed.errors:
                    st.text(f"Line {e.line_no}: {e.raw!r} -- {e.message}")
                ok = False
            elif not parsed.entries:
                st.info(f"Paste at least one 'nuclide, value' line for {label}.")
                ok = False

        if ok:
            try:
                canon_t0 = canonicalize(parse_t0.entries, t0_unit)
                canon_today = canonicalize(parse_today.entries, today_unit)
                with st.spinner("Fitting the age with Monte Carlo uncertainty..."):
                    result = solve_age_from_entries(
                        parse_t0.entries,
                        canon_t0,
                        parse_today.entries,
                        canon_today,
                        default_rel_sigma=default_sigma_pct / 100.0,
                        n_trials=n_trials,
                        coverage_k=coverage_k,
                    )
            except ValidationError as exc:
                st.error(str(exc))
            else:
                st.session_state["age_result"] = result
                st.session_state["age_canon_today"] = canon_today
                st.session_state["age_measurement_date"] = (
                    measurement_date.isoformat() if measurement_date is not None else None
                )

    if "age_result" not in st.session_state:
        return

    result = st.session_state["age_result"]
    canon_today = st.session_state["age_canon_today"]

    st.divider()
    st.subheader("Results — age")
    if not result.resolvable:
        # Don't show a misleading age number when we can't actually tell --
        # explain plainly why instead (the "Can't determine an age" warnings
        # carry the reason).
        st.error("**Couldn't work out an age from these numbers.**")
        reasons = [w for w in result.warnings if "Can't determine an age" in w]
        for r in reasons:
            st.markdown(f"- {r.split(':', 1)[1].strip()}")
    elif math.isfinite(result.age_s_median):
        col_med, col_lo, col_hi = st.columns(3)
        col_med.metric("Median age", age_readable(result.age_s_median))
        col_lo.metric("95% low", age_readable(result.age_s_lo))
        col_hi.metric("95% high", age_readable(result.age_s_hi))
        st.caption(
            f"Best-fit age: {age_readable(result.age_s)}. "
            + (
                f"{result.n_trials:,} Monte Carlo trials."
                if result.n_trials
                else "All uncertainties zero — no spread."
            )
            + f" Goodness of fit chi²/dof = {result.chi2_per_dof:.3g} (~1 is good)."
        )
        meas_iso = st.session_state.get("age_measurement_date")
        if meas_iso:
            meas = date.fromisoformat(meas_iso)
            origin = date_from_age(meas, result.age_s_median)
            lo = date_from_age(meas, result.age_s_hi)  # older age -> earlier date
            hi = date_from_age(meas, result.age_s_lo)
            st.info(
                f"**Implied origin date:** {origin.isoformat()} "
                f"(95% range {lo.isoformat()} – {hi.isoformat()}), "
                f"measured on {meas.isoformat()}."
            )
    if result.ambiguous_ages_s:
        st.warning(
            "**More than one age fits.** These ages all match the measurements "
            "about equally well: "
            + ", ".join(age_readable(t) for t in result.ambiguous_ages_s)
            + ". Measuring another nuclide would break the tie."
        )

    for w in result.warnings:
        if "closed system" in w:
            st.caption(f"ℹ️ {w}")
        elif "Can't determine an age" in w or "Ambiguous age" in w:
            continue  # shown above (headline / reasons)
        elif "Poor fit" in w:
            st.error(w)
        else:
            st.warning(w)

    st.markdown(
        "**Self-check** — the original composition decayed forward by the "
        "best-fit age, compared with what you measured today:"
    )
    age_table = _age_results_table(canon_today, result)
    st.dataframe(age_table, use_container_width=True, hide_index=True)
    _download_buttons(age_table, "age_forward_check", "age")


# Q&A results layout: each verdict maps to the st.* box level and the leading
# answer word for its question ("Is the sample the right amount of the right
# stuff?" -> "No." etc.).
_COMPAT_ANSWER = {
    "compatible": ("success", "✅ **Yes.**"),
    "marginal": ("warning", "⚠️ **Borderline.**"),
    "incompatible": ("error", "❌ **No.**"),
}

# Question 1 (amounts and all), sentence per verdict.
_COMPAT_Q1_TEXT = {
    "compatible": (
        "Aged {age}, the assumed sample predicts today's measurement "
        "to within its stated uncertainty"
    ),
    "marginal": (
        "Aged {age}, the prediction comes close to today's measurement, "
        "but the remaining mismatch is more than measurement scatter "
        "comfortably explains"
    ),
    "incompatible": (
        "Aged {age}, the assumed sample predicts today's values well "
        "outside what you measured"
    ),
}

# Question 2 (proportions only), sentence per verdict.
_COMPAT_Q2_TEXT = {
    "compatible": (
        "Setting the total amount aside, the nuclide-to-nuclide "
        "proportions match"
    ),
    "marginal": (
        "The nuclide-to-nuclide proportions almost fit, but there is "
        "real tension left"
    ),
    "incompatible": (
        "Even setting the total amount aside, the nuclide-to-nuclide "
        "proportions don't match"
    ),
}


def _compat_total_phrase(scale: float) -> str:
    """One plain sentence about the overall amount, from the fitted scale.
    Never phrased as a percent-off (a x0.3 scale is '3x too much assumed',
    not '70% too high' -- percents mislead far from 1)."""
    if not math.isfinite(scale):
        return ""
    if abs(scale - 1.0) < 0.05:
        return " The measured total itself is about right."
    if scale >= 1.0:
        return (
            f" The measured total is about {scale:.2g}× what the "
            "assumed sample predicts."
        )
    return (
        f" The measured total is only about {scale:.0%} of what the "
        "assumed sample predicts."
    )


def _fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "—"
    return "< 0.0001" if p < 1e-4 else f"{p:.3g}"


def _compat_results_table(canon_today, result) -> pd.DataFrame:
    unit_label = _quantity_column_label(canon_today)
    rows = []
    for r in result.residuals:
        rows.append(
            {
                "Nuclide": r.nuclide,
                "Half-life": half_life_readable(r.nuclide),
                f"Measured today ({unit_label})": _fmt(
                    atoms_to_display(r.nuclide, r.measured_atoms, canon_today)
                ),
                f"Assumed, decayed forward ({unit_label})": _fmt(
                    atoms_to_display(r.nuclide, r.modeled_atoms, canon_today)
                ),
                "Mismatch": (
                    f"{r.mismatch_rel:+.2%}"
                    if math.isfinite(r.mismatch_rel)
                    else "∞ (measured 0)"
                ),
                "Pull": f"{r.mismatch_sigma:+.1f}σ",
            }
        )
    return pd.DataFrame(rows)


def _compat_tab() -> None:
    st.caption(
        "You have a **hypothesis**: this sample started as a particular composition "
        "and is a particular age. This checks whether today's measurement backs that "
        "up — no age is solved, the age and starting point are both things you assert."
    )
    _beta_note("Checking a hypothesis scores your measurement against one fixed prediction.")

    with st.container(border=True):
        _panel_header("cmp", "COMPATIBILITY CHECK")
        st.subheader("Assumed original composition")
        t0_text = _input_text(
            "cmp_t0",
            "Paste 'nuclide, value' — the composition you believe the sample started as",
            "Cs-137, 1.0e15\nSr-90, 4.0e14",
            height=140,
        )
        t0_unit, _ = _unit_picker("cmp_t0")

        age_s, age_label, age_error = _interval_input(
            "cmp",
            elapsed_label="Assumed age",
            reference_label="Assumed origin / manufacture date",
            target_label="Measurement date",
        )

        st.subheader("Measured composition today")
        today_text = _input_text(
            "cmp_today",
            "Paste 'nuclide, value[, uncertainty]' — what the sample measures now",
            "Cs-137, 5.0e14, 3%\nSr-90, 2.1e14, 3%",
            height=140,
        )
        today_unit, _ = _unit_picker("cmp_today")

        with st.expander("Advanced (uncertainty settings)"):
            default_sigma_pct = st.number_input(
                "Default uncertainty for today-lines without one (%, 1σ, as a fraction of the value)",
                min_value=0.0,
                max_value=100.0,
                value=5.0,
                key="cmp_sigma",
                help=(
                    "Used only for today-lines where you didn't give an uncertainty. "
                    "The check weighs each mismatch against this: a tight uncertainty "
                    "makes the test strict, a loose one makes it forgiving."
                ),
            )
            coverage_k = _sigma_convention_selector("cmp")

        closed_system = st.checkbox(
            "I understand this check assumes a **closed system** and that the assumed "
            "original composition is complete for every measured chain.",
            key="cmp_closed",
        )
        run = st.button(
            "Check compatibility", type="primary", disabled=not closed_system,
            key="cmp_run", use_container_width=True,
        )
        if not closed_system:
            st.caption("Acknowledge the assumptions to enable the check.")

    if run:
        parse_t0 = parse_paste(t0_text)
        parse_today = parse_paste(today_text)
        ok = True
        if age_error:
            st.error(age_error)
            ok = False
        elif age_s is None or age_s <= 0:
            st.error("The assumed age must be greater than zero.")
            ok = False
        for label, parsed in [("original", parse_t0), ("today", parse_today)]:
            if parsed.errors:
                st.error(f"Fix the following in the {label} paste:")
                for e in parsed.errors:
                    st.text(f"Line {e.line_no}: {e.raw!r} -- {e.message}")
                ok = False
            elif not parsed.entries:
                st.info(f"Paste at least one 'nuclide, value' line for {label}.")
                ok = False

        if ok:
            try:
                canon_t0 = canonicalize(parse_t0.entries, t0_unit)
                canon_today = canonicalize(parse_today.entries, today_unit)
                result = check_compatibility_from_entries(
                    canon_t0,
                    parse_today.entries,
                    canon_today,
                    age_s,
                    default_rel_sigma=default_sigma_pct / 100.0,
                    coverage_k=coverage_k,
                )
            except ValidationError as exc:
                st.error(str(exc))
            else:
                st.session_state["cmp_result"] = result
                st.session_state["cmp_canon_today"] = canon_today
                st.session_state["cmp_age_label"] = age_label

    if "cmp_result" not in st.session_state:
        return

    result = st.session_state["cmp_result"]
    canon_today = st.session_state["cmp_canon_today"]
    age_label = st.session_state["cmp_age_label"]

    st.divider()
    st.subheader("Results — compatibility")

    st.markdown("**Is the sample the right amount of the right stuff?**")
    level, answer = _COMPAT_ANSWER[result.verdict]
    getattr(st, level)(
        f"{answer} {_COMPAT_Q1_TEXT[result.verdict].format(age=age_label)} "
        f"(χ²/dof = {result.chi2_per_dof:.3g}, p = {_fmt_p(result.p_value)})."
    )

    st.markdown("**Are at least the proportions right?**")
    if result.ratio_testable:
        level, answer = _COMPAT_ANSWER[result.verdict_scaled]
        getattr(st, level)(
            f"{answer} {_COMPAT_Q2_TEXT[result.verdict_scaled]} "
            f"(p = {_fmt_p(result.p_value_scaled)})."
            + _compat_total_phrase(result.scale)
        )
    else:
        st.info(
            "— Can't say: only one nuclide was measured, so there are no "
            "proportions to test separately from the amount."
        )

    st.caption(
        "Read p as the chance that measurement scatter alone produces a mismatch "
        "this big: a small p argues against the theory. For χ²/dof, ~1 is a good match."
    )

    for w in result.warnings:
        if "closed system" in w:
            st.caption(f"ℹ️ {w}")
        elif "cannot arise" in w:
            st.error(w)
        else:
            st.warning(w)

    st.markdown(
        "**Per-nuclide detail** — measured today vs the assumed original decayed "
        "forward by the assumed age. 'Pull' is the mismatch in units of its "
        "uncertainty (±1σ is a normal miss, beyond ±3σ is a real disagreement):"
    )
    table = _compat_results_table(canon_today, result)
    st.dataframe(table, use_container_width=True, hide_index=True)
    _download_buttons(table, "compatibility_check", "cmp")


def main() -> None:
    st.set_page_config(
        page_title="Decay Fingerprint Tool", page_icon="☢️", layout="wide"
    )
    st.title("☢️ Decay Fingerprint Tool")
    st.caption(
        "Radionuclide decay, reverse reconstruction, and age-dating for waste-management "
        "and health-physics work. All decay physics comes from the published, validated "
        "`radioactivedecay` library (ICRP-107 data) — this app is a thin, tested wrapper around it."
    )
    st.warning(
        "**Scope boundary:** decay only — no spontaneous-fission ingrowth or "
        "neutron-induced activation. Not for reactor-burnup fingerprints without "
        "understanding this.",
        icon="⚠️",
    )
    st.divider()

    tab_forward, tab_reverse, tab_age, tab_compat = st.tabs(
        [
            "Forward decay",
            "Reconstruct original · beta",
            "Find the age · beta",
            "Compatibility check · beta",
        ]
    )
    with tab_forward:
        _forward_tab()
    with tab_reverse:
        _reverse_tab()
    with tab_age:
        _age_tab()
    with tab_compat:
        _compat_tab()

    st.divider()
    with st.expander("How to use this tool"):
        st.markdown(
            "**Forward decay** — what does this fingerprint look like after some time?\n\n"
            "1. **Paste your fingerprint** — one `nuclide, value` per line "
            "(e.g. `Cs-137, 3.7e9`). Comma, tab, or space all work as the "
            "separator, so pasting straight out of a spreadsheet is fine.\n"
            "2. **Pick the unit** the values are in — Activity, Specific "
            "activity, Mass, Amount, or a Relative fraction/percent. For "
            "Relative units, also choose whether you're entering a fraction "
            "(0-1) or a percent (0-100).\n"
            "3. **Set 'Decay to'** — how far forward in time to run the decay, "
            "and the time unit.\n"
            "4. **Click Decay.** The table shows every nuclide present at "
            "that time, including progeny that grew in (not just what you "
            "pasted), sorted by quantity.\n"
            "5. **Filter out short-lived nuclides** (optional) — tick the "
            "checkbox to hide anything (including stable end-products) "
            "with a half-life below the threshold you set.\n\n"
            "**Reverse (Mode B)** — what did this sample look like when it was made, "
            "given that I know how old it is?\n\n"
            "1. **Paste today's measured fingerprint** the same way, optionally adding "
            "a third column with each line's measurement uncertainty (`, 5%` or `± 1e8`).\n"
            "2. **Pick the unit** — the same unit list as forward.\n"
            "3. **Enter the known age** of the sample.\n"
            "4. **Acknowledge the closed-system assumption** and click Reconstruct.\n"
            "5. **Read the flags, not just the numbers.** Every nuclide is shown — "
            "none are withheld — but 'Confidence' tells you how firmly the back-solve "
            "fixes each amount this far back, 'Assumptions' tells you "
            "what the value depends on that wasn't measured, and if any member of a "
            "decay chain fails, the whole chain is flagged. The forward-check overlay "
            "re-decays the answer to verify it reproduces your input.\n\n"
            "**Age (Mode A)** — how old is this sample, given I know what it started as?\n\n"
            "1. **Paste the known original composition** (e.g. as manufactured/certified) — "
            "lines are treated as exact unless you add an uncertainty column.\n"
            "2. **Paste today's measured composition** — lines without an uncertainty "
            "get the configurable default. Absolute units only (no fractions).\n"
            "3. **Acknowledge the assumptions** and click Solve for age.\n"
            "4. **Read the verdict**: median age with a 95% interval, a residual "
            "table showing how well each nuclide fits at that age (and whether it "
            "actually constrains the age), plus loud flags when the age is not "
            "resolvable, when two ages fit equally well, or when the inputs are "
            "inconsistent with closed-system decay.\n\n"
            "**Compatibility check** — I already have a theory (started as *this*, is "
            "*this* old); does the measurement back it up?\n\n"
            "1. **Paste the assumed original composition** and pick its unit.\n"
            "2. **Enter the assumed age** (elapsed or by dates).\n"
            "3. **Paste today's measured composition** with uncertainties, and pick its unit.\n"
            "4. **Acknowledge the assumptions** and click Check compatibility.\n"
            "5. **Read the two answers.** Nothing is solved — the assumed original is "
            "decayed forward by the assumed age and compared with the measurement. You "
            "get a yes / borderline / no answer to two questions: *is the sample the "
            "right amount of the right stuff?* (amounts and all), and *are at least the "
            "proportions right?* (total amount set aside — useful when you trust the "
            "ratios but not the absolute quantities). Any measured nuclide the assumed "
            "origin can't produce is flagged loudly, and a per-nuclide table shows each "
            "mismatch as a pull in σ.\n\n"
            "**Copy table for Excel** — open that section and click the copy icon to "
            "grab the results as tab-separated text ready to paste into a spreadsheet.\n\n"
            "**Shared conveniences (all tabs):**\n"
            "- **Upload instead of paste** — drop a CSV or XLSX results table "
            "(e.g. a gamma-spec export); the nuclide, value, and uncertainty columns "
            "are auto-detected and shown. Non-UTF-8 encodings, `;` delimiters, decimal "
            "commas, and metadata preamble rows are handled.\n"
            "- **By date** — instead of an elapsed interval, give a reference date and a "
            "target/measurement date; the interval is computed for you. On the Age tab, "
            "supplying a measurement date converts the solved age into an implied "
            "origin/production date.\n"
            "- **Uncertainty convention** — tell the tool whether pasted/uploaded "
            "uncertainties are 1σ, 2σ, or 95% (k ≈ 2) so the Monte Carlo intervals are "
            "scaled correctly (Advanced options, reverse and age tabs).\n"
            "- **Download** — every results table has CSV and JSON download buttons.\n\n"
            "**Units** — activity (Bq…TBq, dpm, Ci…pCi), specific activity (Bq/g, Bq/kg), "
            "mass (g…t incl. µg), amount (mol, atoms), and relative fraction/percent."
        )

    with st.expander("Data & library credits, references, and how to cite"):
        st.markdown(
            "**Data & library credits** — this tool is a thin interface over "
            "[`radioactivedecay`](https://github.com/radioactivedecay/radioactivedecay), "
            "created by **Alex Malins and Thom Lemoine**, with Ian Cullen and other "
            "contributors (MIT License, © 2020–2024 Japan Atomic Energy Agency & "
            "contributors). It performs all decay-chain physics and unit conversions; "
            "this app adds none of its own.\n\n"
            "**Reverse-mode method** — the reverse mode's design (forward-model "
            "back-solve, Monte Carlo uncertainty propagation, the analytical-"
            "resolvability gate applied before MC, and short-lived-intermediate "
            "pruning) transfers the pattern published in **DQPB**:\n"
            "> Timothy Pollard, Jon Woodhead, John Hellstrom, John Engel, Roger Powell "
            "& Russell Drysdale, *DQPB: software for calculating disequilibrium U–Pb "
            "ages*. Geochronology, **5**, 181–196 (2023). DOI: "
            "[10.5194/gchron-5-181-2023](https://doi.org/10.5194/gchron-5-181-2023).\n\n"
            "DQPB's underlying package [`pysoplot`](https://pypi.org/project/pysoplot/) "
            "(MIT License) was studied as the reference implementation; the pattern is "
            "transferred, no code is copied. The governing decay-chain equations are "
            "**Bateman's** (H. Bateman, *Solution of a system of differential equations "
            "occurring in the theory of radioactive transformations*, Proc. Cambridge "
            "Philos. Soc., **15**, 423–427, 1910), which the validation suite also "
            "evaluates directly as an independent cross-check of the engine.\n\n"
            "If you use results from this tool in research, please cite the library's "
            "own paper, per their request:\n"
            "> Alex Malins & Thom Lemoine, *radioactivedecay: A Python package for "
            "radioactive decay calculations*. Journal of Open Source Software, **7** (71), "
            "3318 (2022). DOI: [10.21105/joss.03318](https://doi.org/10.21105/joss.03318).\n\n"
            "Nuclear data:\n"
            "- Decay data: ICRP, 2008. *Nuclear Decay Data for Dosimetric Calculations*, "
            "ICRP Publication 107, Ann. ICRP 38(3). © 2008 A. Endo and K.F. Eckerman.\n"
            "- Atomic mass data: W.J. Huang et al. 2021, *AME2020 (I)*, Chinese Phys. C "
            "45 030002; Meng Wang et al. 2021, *AME2020 (II)*, Chinese Phys. C 45 030003; "
            "F.G. Kondev et al. 2021, *NUBASE2020*, Chinese Phys. C 45 030001. Source: "
            "[AMDC](https://www-nds.iaea.org/amdc/)."
        )

    st.caption(
        "🧪 This tool is in **beta**. Spotted a wrong number, a confusing label, or "
        "something missing? "
        "[Report it on GitHub](https://github.com/Rolleroo/decay-fingerprint-website/issues) "
        "— include the tab, your input lines, and what you expected. The source code "
        "is [public](https://github.com/Rolleroo/decay-fingerprint-website)."
    )
    st.caption(version_markdown())


if __name__ == "__main__":
    main()
