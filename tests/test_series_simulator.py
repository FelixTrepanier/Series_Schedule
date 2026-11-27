import pytest

from series_schedule import SeriesSimulator


@pytest.mark.parametrize(
    "kwargs",
    [
        {"schedule": ["H", "A"], "neutral_site_prob": 0.5, "home_advantage": 0.1},
        {"schedule": [], "neutral_site_prob": 0.5, "home_advantage": 0.1},
        {"schedule": ["H", "X", "A"], "neutral_site_prob": 0.5, "home_advantage": 0.1},
        {"schedule": ["H", "A", "H"], "neutral_site_prob": 1.2, "home_advantage": 0.1},
        {"schedule": ["H", "A", "H"], "neutral_site_prob": -0.1, "home_advantage": 0.1},
        {"schedule": ["H", "A", "H"], "neutral_site_prob": 0.5, "home_advantage": 0.1, "team_1_wins": -1},
        {"schedule": ["H", "A", "H"], "neutral_site_prob": 0.5, "home_advantage": 0.1, "team_1_wins": 2, "team_2_wins": 2},
    ],
)
def test_invalid_init_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SeriesSimulator(**kwargs)


def test_sim_game_probability_clamping() -> None:
    sim = SeriesSimulator(["H", "A", "N"], neutral_site_prob=0.95, home_advantage=0.2, seed=1)
    assert sim._win_prob("H") == 1.0
    assert sim._win_prob("A") == pytest.approx(0.75)
    assert sim._win_prob("N") == pytest.approx(0.95)
    assert sim.sim_game("H", (0, 0)) == (1, 0)


def test_sim_series_columns_and_outcome() -> None:
    sim = SeriesSimulator(["H", "H", "A", "A", "H", "A", "H"], neutral_site_prob=1.0, home_advantage=0.0, seed=0)
    df = sim.sim_series()
    assert len(df) == 1
    assert df.loc[0, "team_1_series_win"] == 1
    assert df.loc[0, "team_2_series_win"] == 0
    assert df.loc[0, "series_game_count"] == 4
    assert df.loc[0, "series_final_score"] == "4-0"
    assert df.loc[0, "game_4_series_score"] == "4-0"
    assert df.loc[0, "game_5_series_score"] is None


def test_sim_multiple_series_reproducible() -> None:
    schedule = ["H", "H", "A", "A", "H", "A", "H"]
    sim1 = SeriesSimulator(schedule, neutral_site_prob=0.5, home_advantage=0.1, seed=123)
    sim2 = SeriesSimulator(schedule, neutral_site_prob=0.5, home_advantage=0.1, seed=123)
    df1 = sim1.sim_multiple_series(50)
    df2 = sim2.sim_multiple_series(50)
    assert len(df1) == 50
    assert df1.equals(df2)


def test_sim_multiple_series_zero_and_negative_count() -> None:
    sim = SeriesSimulator(["H", "A", "H"], neutral_site_prob=0.5, home_advantage=0.1)
    df = sim.sim_multiple_series(0)
    assert len(df) == 0
    assert "series_final_score" in df.columns
    assert "game_3_series_score" in df.columns

    with pytest.raises(ValueError):
        sim.sim_multiple_series(-1)


def test_exact_win_probability() -> None:
    sim_neutral = SeriesSimulator(["N", "N", "N", "N", "N"], neutral_site_prob=0.5, home_advantage=0.1)
    assert sim_neutral.exact_win_probability() == pytest.approx(0.5)

    sim_one = SeriesSimulator(["H"], neutral_site_prob=0.5, home_advantage=0.15)
    assert sim_one.exact_win_probability() == pytest.approx(0.65)

    assert sim_neutral.exact_win_probability(team_1_wins=3, team_2_wins=1) == 1.0
    assert sim_neutral.exact_win_probability(team_1_wins=1, team_2_wins=3) == 0.0
