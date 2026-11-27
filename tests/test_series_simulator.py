import unittest

from series_schedule import SeriesSimulator


class TestSeriesSimulatorValidation(unittest.TestCase):
    def test_even_schedule_raises(self) -> None:
        with self.assertRaises(ValueError):
            SeriesSimulator(["H", "A"], neutral_site_prob=0.5, home_advantage=0.1)

    def test_empty_schedule_raises(self) -> None:
        with self.assertRaises(ValueError):
            SeriesSimulator([], neutral_site_prob=0.5, home_advantage=0.1)

    def test_invalid_location_raises(self) -> None:
        with self.assertRaises(ValueError):
            SeriesSimulator(["H", "X", "A"], neutral_site_prob=0.5, home_advantage=0.1)

    def test_invalid_neutral_prob_raises(self) -> None:
        with self.assertRaises(ValueError):
            SeriesSimulator(["H", "A", "H"], neutral_site_prob=1.2, home_advantage=0.1)

    def test_negative_wins_raises(self) -> None:
        with self.assertRaises(ValueError):
            SeriesSimulator(["H", "A", "H"], neutral_site_prob=0.5, home_advantage=0.1, team_1_wins=-1)


class TestSeriesSimulatorBehavior(unittest.TestCase):
    def test_sim_game_probability_clamping(self) -> None:
        sim = SeriesSimulator(["H", "A", "N"], neutral_site_prob=0.95, home_advantage=0.2, seed=1)
        self.assertEqual(sim._win_prob("H"), 1.0)
        self.assertAlmostEqual(sim._win_prob("A"), 0.75)
        self.assertAlmostEqual(sim._win_prob("N"), 0.95)
        # Guaranteed win at home
        self.assertEqual(sim.sim_game("H", (0, 0)), (1, 0))

    def test_sim_series_columns_and_outcome(self) -> None:
        sim = SeriesSimulator(["H", "H", "A", "A", "H", "A", "H"], neutral_site_prob=1.0, home_advantage=0.0, seed=0)
        df = sim.sim_series()
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "team_1_series_win"], 1)
        self.assertEqual(df.loc[0, "team_2_series_win"], 0)
        self.assertEqual(df.loc[0, "series_game_count"], 4)
        self.assertEqual(df.loc[0, "series_final_score"], "4-0")
        self.assertEqual(df.loc[0, "game_4_series_score"], "4-0")
        self.assertIsNone(df.loc[0, "game_5_series_score"])

    def test_sim_multiple_series_reproducible(self) -> None:
        schedule = ["H", "H", "A", "A", "H", "A", "H"]
        sim1 = SeriesSimulator(schedule, neutral_site_prob=0.5, home_advantage=0.1, seed=123)
        sim2 = SeriesSimulator(schedule, neutral_site_prob=0.5, home_advantage=0.1, seed=123)
        df1 = sim1.sim_multiple_series(50)
        df2 = sim2.sim_multiple_series(50)
        self.assertEqual(len(df1), 50)
        self.assertTrue(df1.equals(df2))

    def test_sim_multiple_series_zero_count(self) -> None:
        sim = SeriesSimulator(["H", "A", "H"], neutral_site_prob=0.5, home_advantage=0.1)
        df = sim.sim_multiple_series(0)
        self.assertEqual(len(df), 0)
        self.assertIn("series_final_score", df.columns)
        self.assertIn("game_3_series_score", df.columns)

    def test_exact_win_probability(self) -> None:
        # Neutral 50/50 series has exact 0.5 win probability regardless of length
        sim_neutral = SeriesSimulator(["N", "N", "N", "N", "N"], neutral_site_prob=0.5, home_advantage=0.1)
        self.assertAlmostEqual(sim_neutral.exact_win_probability(), 0.5)

        # Best-of-1 at home
        sim_one = SeriesSimulator(["H"], neutral_site_prob=0.5, home_advantage=0.15)
        self.assertAlmostEqual(sim_one.exact_win_probability(), 0.65)

        # Already won
        self.assertEqual(sim_neutral.exact_win_probability(team_1_wins=3, team_2_wins=1), 1.0)
        self.assertEqual(sim_neutral.exact_win_probability(team_1_wins=1, team_2_wins=3), 0.0)


if __name__ == "__main__":
    unittest.main()
