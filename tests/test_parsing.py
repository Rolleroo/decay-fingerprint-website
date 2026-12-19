import pytest

from app.parsing import parse_paste


def test_three_spellings_resolve_identically():
    result = parse_paste("Cs-137, 1\nCs137, 1\n137Cs, 1")
    # all three are the same nuclide -> duplicate detection should fire,
    # proving they normalized to the same canonical name.
    assert not result.entries
    assert len(result.errors) == 3
    assert all("Duplicate" in e.message for e in result.errors)


def test_metastable_preserved_across_spellings():
    for spelling in ["Tc-99m", "Tc99m", "99mTc"]:
        result = parse_paste(f"{spelling}, 5")
        assert result.ok, result.errors
        assert result.entries[0].nuclide == "Tc-99m"


def test_ground_state_not_confused_with_metastable():
    result = parse_paste("Tc-99, 5\nTc-99m, 5")
    assert result.ok
    names = {e.nuclide for e in result.entries}
    assert names == {"Tc-99", "Tc-99m"}


def test_casing_and_whitespace_tolerance():
    result = parse_paste("  CS-137  ,   10  ")
    assert result.ok
    assert result.entries[0].nuclide == "Cs-137"
    assert result.entries[0].value == 10.0


def test_unknown_nuclide_is_flagged_not_guessed():
    result = parse_paste("Xx-999, 1")
    assert not result.ok
    assert result.errors[0].line_no == 1
    assert "Unrecognized" in result.errors[0].message


def test_one_bad_line_does_not_break_the_rest():
    result = parse_paste("Cs-137, 10\nXx-999, 1\nCo-60, 5")
    assert len(result.entries) == 2
    assert {e.nuclide for e in result.entries} == {"Cs-137", "Co-60"}
    assert len(result.errors) == 1
    assert result.errors[0].line_no == 2


def test_duplicate_nuclide_is_flagged_as_error():
    result = parse_paste("Cs-137, 10\nCs-137, 5")
    assert not result.ok
    assert len(result.errors) == 2
    assert not result.entries


def test_duplicate_does_not_suppress_unrelated_errors():
    result = parse_paste("Cs-137, 10\nCs-137, 5\nXx-999, 1\nCo-60, 7")
    assert {e.nuclide for e in result.entries} == {"Co-60"}
    messages = [e.message for e in result.errors]
    assert any("Duplicate" in m for m in messages)
    assert any("Unrecognized" in m for m in messages)


def test_blank_lines_are_skipped():
    result = parse_paste("Cs-137, 10\n\n\nCo-60, 5\n")
    assert result.ok
    assert len(result.entries) == 2


def test_empty_input_handled_gracefully():
    result = parse_paste("")
    assert result.ok
    assert result.entries == []
    assert result.errors == []


def test_single_line_input():
    result = parse_paste("Cs-137, 10")
    assert result.ok
    assert len(result.entries) == 1


def test_line_with_no_separator_at_all_is_an_error():
    result = parse_paste("Cs-13710")
    assert not result.ok
    assert "format" in result.errors[0].message.lower()


def test_tab_separated_line_parses_like_excel_paste():
    # Copying two adjacent spreadsheet cells and pasting lands as
    # tab-separated, not comma-separated.
    result = parse_paste("Cs-137\t10\nCo-60\t5")
    assert result.ok, result.errors
    assert {(e.nuclide, e.value) for e in result.entries} == {("Cs-137", 10.0), ("Co-60", 5.0)}


def test_space_separated_line_parses():
    result = parse_paste("Cs-137 10\nCo-60 5")
    assert result.ok, result.errors
    assert {(e.nuclide, e.value) for e in result.entries} == {("Cs-137", 10.0), ("Co-60", 5.0)}


def test_multiple_spaces_between_nuclide_and_value_parses():
    result = parse_paste("Cs-137      10")
    assert result.ok, result.errors
    assert result.entries[0].nuclide == "Cs-137"
    assert result.entries[0].value == 10.0


def test_comma_wins_over_tab_and_space_if_present():
    result = parse_paste("Cs-137, 10\t")
    assert result.ok, result.errors
    assert result.entries[0].nuclide == "Cs-137"
    assert result.entries[0].value == 10.0


def test_tab_wins_over_space_if_no_comma():
    result = parse_paste("Cs-137\t10 extra")
    # tab is the separator, so "10 extra" is the (invalid) value token --
    # confirms tab beats space rather than space splitting first.
    assert not result.ok
    assert "not a number" in result.errors[0].message.lower()


def test_negative_value_rejected():
    result = parse_paste("Cs-137, -5")
    assert not result.ok
    assert "negative" in result.errors[0].message.lower()


def test_zero_value_allowed():
    result = parse_paste("Cs-137, 0")
    assert result.ok
    assert result.entries[0].value == 0.0


def test_non_numeric_value_rejected():
    result = parse_paste("Cs-137, abc")
    assert not result.ok
    assert "not a number" in result.errors[0].message.lower()


def test_nan_and_inf_rejected():
    result = parse_paste("Cs-137, nan\nCo-60, inf")
    assert not result.ok
    assert len(result.errors) == 2


def test_too_many_lines_is_rejected_as_a_dos_guard():
    from app.parsing import MAX_INPUT_LINES

    text = "\n".join(["Cs-137, 1"] * (MAX_INPUT_LINES + 1))
    result = parse_paste(text)
    assert not result.ok
    assert result.entries == []
    assert "Too many input lines" in result.errors[0].message


def test_at_the_line_limit_still_parses():
    # A legitimately large-but-bounded paste must still work.
    from app.parsing import MAX_INPUT_LINES

    text = "\n".join(["Cs-137, 1"] + ["Co-60, 1"] * (MAX_INPUT_LINES - 1))
    result = parse_paste(text)
    # Duplicates aside, the size guard itself must not fire.
    assert not any("Too many input lines" in e.message for e in result.errors)


# --- optional uncertainty field (reverse-mode input; forward ignores it) ---


def test_no_uncertainty_field_leaves_uncertainty_none():
    result = parse_paste("Cs-137, 10")
    assert result.ok
    assert result.entries[0].uncertainty is None


def test_percent_uncertainty_stored_as_relative_fraction():
    result = parse_paste("Cs-137, 1000, 5%")
    assert result.ok, result.errors
    e = result.entries[0]
    assert e.value == 1000.0
    assert e.uncertainty == pytest.approx(0.05)
    assert e.uncertainty_is_relative


def test_absolute_uncertainty_via_comma_plusminus_and_space():
    for line in ["Cs-137, 1000, 50", "Cs-137, 1000 ± 50", "Cs-137, 1000 +- 50", "Cs-137 1000 50"]:
        result = parse_paste(line)
        assert result.ok, (line, result.errors)
        e = result.entries[0]
        assert (e.value, e.uncertainty, e.uncertainty_is_relative) == (1000.0, 50.0, False), line


def test_tab_separated_third_column_is_uncertainty():
    result = parse_paste("Cs-137\t1000\t5%")
    assert result.ok, result.errors
    assert result.entries[0].uncertainty == pytest.approx(0.05)


def test_thousands_separator_is_flagged_not_misread_as_uncertainty():
    # "1,000" must never silently become value=1 with uncertainty=0.
    result = parse_paste("Cs-137, 1,000")
    assert not result.ok
    assert "thousands" in result.errors[0].message.lower()


def test_negative_or_nonnumeric_uncertainty_rejected():
    result = parse_paste("Cs-137, 1000, -5\nCo-60, 10, abc")
    assert not result.ok
    assert len(result.errors) == 2


def test_more_than_two_numeric_fields_is_an_error():
    result = parse_paste("Cs-137, 1, 2, 3")
    assert not result.ok
    assert "Too many fields" in result.errors[0].message


# --- review 2026-12-19: below-detection-limit entries ---


@pytest.mark.parametrize("value", ["<1.2", "< 1.2", "<=0.5", "ND", "BDL", "<MDA"])
def test_below_detection_limit_values_get_a_clear_error(value):
    result = parse_paste(f"Am-241, {value}")
    assert not result.entries
    assert "below-detection-limit" in result.errors[0].message
