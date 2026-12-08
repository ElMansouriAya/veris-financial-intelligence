from __future__ import annotations

import pytest

from enterprise_ui.state import BASE_REVENUE, cache_path_for, make_profile, normalize_base_revenue


def test_default_base_revenue_keeps_the_existing_cache_name():
    expected = "forecasts_retail_realiste_1500d_seed42_sel1200_v2.sqlite"

    assert BASE_REVENUE == 85000.0
    assert cache_path_for("retail", "realiste", 1500).name == expected
    assert cache_path_for("retail", "realiste", 1500, 85000).name == expected


def test_custom_base_revenue_changes_profile_and_cache_key():
    profile = make_profile("retail", "realiste", 1500, 125000.5)
    path = cache_path_for("retail", "realiste", 1500, 125000.5)

    assert profile.ca_mensuel_base == 125000.5
    assert "base125000p5" in path.name
    assert path != cache_path_for("retail", "realiste", 1500)


@pytest.mark.parametrize("value", [None, "", 0, -1, float("inf"), float("nan")])
def test_base_revenue_rejects_non_positive_or_non_finite_values(value):
    with pytest.raises(ValueError, match="positive number"):
        normalize_base_revenue(value)
