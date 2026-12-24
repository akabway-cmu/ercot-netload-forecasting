from netload.data import check_quality, load_ercot


def test_four_full_years_with_no_gaps():
    q = check_quality(load_ercot())
    assert q["rows"] == 4 * 8760 + 24  # 2024 is a leap year
    assert q["missing_hours"] == 0
    assert q["duplicate_hours"] == 0
    assert q["missing_values"] == 0


def test_net_load_matches_its_definition():
    q = check_quality(load_ercot())
    assert q["net_load_max_error_mw"] < 1e-3