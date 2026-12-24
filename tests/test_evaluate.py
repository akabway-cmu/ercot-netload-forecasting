from netload.evaluate import point_errors


def test_point_errors_on_a_hand_worked_example():
    actual = [100, 200, 300]
    forecast = [110, 190, 330]
    e = point_errors(actual, forecast)
    assert e["mae_mw"] == 50 / 3
    assert abs(e["rmse_mw"] - (1100 / 3) ** 0.5) < 1e-9
    assert abs(e["mae_pct"] - 100 * (50 / 3) / 200) < 1e-9