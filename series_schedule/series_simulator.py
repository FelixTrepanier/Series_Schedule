from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Sequence

import numpy as np
import pandas as pd

_VALID_LOCATIONS = {"H", "A", "N"}
_PARALLEL_THRESHOLD = 10_000


def _simulate_chunk(
    schedule: list[str],
    neutral_site_prob: float,
    home_advantage: float,
    team_1_wins: int,
    team_2_wins: int,
    chunk_size: int,
    seed: int | None,
) -> list[dict[str, object]]:
    """Simulate a chunk of series in a worker process."""
    sim = SeriesSimulator(
        schedule=schedule,
        neutral_site_prob=neutral_site_prob,
        home_advantage=home_advantage,
        team_1_wins=team_1_wins,
        team_2_wins=team_2_wins,
        seed=seed,
    )
    return [sim._build_series_row(sim._run_series(team_1_wins, team_2_wins)) for _ in range(chunk_size)]


class SeriesSimulator:
    """Simulate best-of-N sports series under a given home/away/neutral schedule."""

    def __init__(
        self,
        schedule: Sequence[str],
        neutral_site_prob: float,
        home_advantage: float,
        team_1_wins: int = 0,
        team_2_wins: int = 0,
        seed: int | None = None,
    ) -> None:
        """
        Initialize the series simulator.

        :param schedule: Sequence of locations where Team 1 plays ('H'=home, 'A'=away, 'N'=neutral).
        :param neutral_site_prob: Probability of Team 1 winning at a neutral site, in [0, 1].
        :param home_advantage: Change in win probability when Team 1 plays at home (or away, negated).
        :param team_1_wins: Default initial win count for Team 1.
        :param team_2_wins: Default initial win count for Team 2.
        :param seed: Optional random seed for reproducible simulations.
        """
        schedule_list = list(schedule)
        if not schedule_list or len(schedule_list) % 2 == 0:
            raise ValueError("Schedule must be non-empty and have an odd number of games.")
        invalid_locations = set(schedule_list) - _VALID_LOCATIONS
        if invalid_locations:
            raise ValueError(f"Schedule contains invalid locations {sorted(invalid_locations)}; expected 'H', 'A', or 'N'.")
        if not 0.0 <= neutral_site_prob <= 1.0:
            raise ValueError("neutral_site_prob must be between 0 and 1.")

        self.schedule: list[str] = schedule_list
        self.series_wins_needed: int = len(schedule_list) // 2 + 1
        self.neutral_site_prob: float = float(neutral_site_prob)
        self.home_advantage: float = float(home_advantage)
        self.seed: int | None = seed
        self._rng: np.random.Generator = np.random.default_rng(seed)

        self._validate_wins(team_1_wins, team_2_wins)
        self.team_1_wins: int = team_1_wins
        self.team_2_wins: int = team_2_wins

    def _validate_wins(self, team_1_wins: int, team_2_wins: int) -> None:
        """Validate that initial win counts are non-negative and consistent with the series length."""
        if team_1_wins < 0 or team_2_wins < 0:
            raise ValueError("Win counts must be non-negative.")
        if team_1_wins > self.series_wins_needed or team_2_wins > self.series_wins_needed:
            raise ValueError(f"Win counts cannot exceed {self.series_wins_needed}.")
        if team_1_wins == self.series_wins_needed and team_2_wins == self.series_wins_needed:
            raise ValueError("Both teams cannot have already won the series.")

    def _resolve_wins(self, team_1_wins: int | None, team_2_wins: int | None) -> tuple[int, int]:
        """Resolve optional win arguments against instance defaults and validate them."""
        w1 = self.team_1_wins if team_1_wins is None else team_1_wins
        w2 = self.team_2_wins if team_2_wins is None else team_2_wins
        self._validate_wins(w1, w2)
        return w1, w2

    def _win_prob(self, game_location: str) -> float:
        """Return Team 1's clamped win probability in [0, 1] for a given game location."""
        if game_location == "H":
            prob = self.neutral_site_prob + self.home_advantage
        elif game_location == "A":
            prob = self.neutral_site_prob - self.home_advantage
        elif game_location == "N":
            prob = self.neutral_site_prob
        else:
            raise ValueError(f"Invalid game location '{game_location}'; expected 'H', 'A', or 'N'.")
        return min(max(prob, 0.0), 1.0)

    def sim_game(self, game_location: str, current_series_score: tuple[int, int]) -> tuple[int, int]:
        """
        Simulate a single game.

        :param game_location: Location where the game is played ('H', 'A', or 'N').
        :param current_series_score: Tuple of (team_1_wins, team_2_wins).
        :return: Updated (team_1_wins, team_2_wins) tuple.
        """
        team_1_win_prob = self._win_prob(game_location)
        team_1_wins, team_2_wins = current_series_score

        if self._rng.random() <= team_1_win_prob:
            team_1_wins += 1
        else:
            team_2_wins += 1

        return team_1_wins, team_2_wins

    def _run_series(self, team_1_wins: int, team_2_wins: int) -> list[tuple[int, int]]:
        """Simulate games from the given score until one team reaches series_wins_needed."""
        series_scores: list[tuple[int, int]] = []
        while team_1_wins < self.series_wins_needed and team_2_wins < self.series_wins_needed:
            game_location = self.schedule[team_1_wins + team_2_wins]
            team_1_wins, team_2_wins = self.sim_game(game_location, (team_1_wins, team_2_wins))
            series_scores.append((team_1_wins, team_2_wins))

        if not series_scores:
            series_scores.append((team_1_wins, team_2_wins))
        return series_scores

    def _build_series_row(self, series_scores: list[tuple[int, int]]) -> dict[str, object]:
        """Build a flat dictionary summarizing a single simulated series."""
        team_1_wins, team_2_wins = series_scores[-1]
        team_1_series_win = int(team_1_wins == self.series_wins_needed)
        team_2_series_win = 1 - team_1_series_win

        row: dict[str, object] = {
            "team_1_series_win": team_1_series_win,
            "team_2_series_win": team_2_series_win,
            "series_game_count": team_1_wins + team_2_wins,
            "series_final_score": f"{team_1_wins}-{team_2_wins}",
        }
        for game_idx in range(len(self.schedule)):
            if game_idx < len(series_scores):
                w1, w2 = series_scores[game_idx]
                row[f"game_{game_idx + 1}_series_score"] = f"{w1}-{w2}"
            else:
                row[f"game_{game_idx + 1}_series_score"] = None
        return row

    def compile_series_results(self, series_scores: list[tuple[int, int]]) -> pd.DataFrame:
        """
        Compile a series' game-by-game scores into a single-row DataFrame.

        :param series_scores: List of (team_1_wins, team_2_wins) tuples from sim_game().
        :return: Pandas DataFrame containing the series results.
        """
        if not series_scores:
            raise ValueError("series_scores must not be empty.")
        return pd.DataFrame([self._build_series_row(series_scores)])

    def sim_series(self, team_1_wins: int | None = None, team_2_wins: int | None = None) -> pd.DataFrame:
        """
        Simulate a single series and return the results.

        :param team_1_wins: Initial Team 1 win count. Defaults to self.team_1_wins.
        :param team_2_wins: Initial Team 2 win count. Defaults to self.team_2_wins.
        :return: Single-row Pandas DataFrame containing the series results.
        """
        w1, w2 = self._resolve_wins(team_1_wins, team_2_wins)
        series_scores = self._run_series(w1, w2)
        return self.compile_series_results(series_scores)

    def sim_multiple_series(
        self,
        count: int,
        team_1_wins: int | None = None,
        team_2_wins: int | None = None,
    ) -> pd.DataFrame:
        """
        Simulate multiple series and return the aggregated results.

        :param count: Number of series to simulate.
        :param team_1_wins: Initial Team 1 win count. Defaults to self.team_1_wins.
        :param team_2_wins: Initial Team 2 win count. Defaults to self.team_2_wins.
        :return: Pandas DataFrame with one row per simulated series.
        """
        if count < 0:
            raise ValueError("count must be non-negative.")
        w1, w2 = self._resolve_wins(team_1_wins, team_2_wins)

        if count == 0:
            columns = [
                "team_1_series_win",
                "team_2_series_win",
                "series_game_count",
                "series_final_score",
                *[f"game_{i + 1}_series_score" for i in range(len(self.schedule))],
            ]
            return pd.DataFrame(columns=columns)

        if count <= _PARALLEL_THRESHOLD:
            rows = [self._build_series_row(self._run_series(w1, w2)) for _ in range(count)]
            return pd.DataFrame(rows)

        # Split work into chunks with independent seeds for safe parallel execution.
        num_workers = min(8, count)
        base_chunk, remainder = divmod(count, num_workers)
        chunk_sizes = [base_chunk + (1 if i < remainder else 0) for i in range(num_workers)]
        worker_seeds = (
            [int(s) for s in self._rng.integers(0, 2**32 - 1, size=num_workers)]
            if self.seed is not None
            else [None] * num_workers
        )

        rows: list[dict[str, object]] = []
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [
                executor.submit(
                    _simulate_chunk,
                    self.schedule,
                    self.neutral_site_prob,
                    self.home_advantage,
                    w1,
                    w2,
                    size,
                    worker_seed,
                )
                for size, worker_seed in zip(chunk_sizes, worker_seeds)
            ]
            for future in futures:
                rows.extend(future.result())

        return pd.DataFrame(rows)

    def exact_win_probability(self, team_1_wins: int | None = None, team_2_wins: int | None = None) -> float:
        """
        Compute the exact theoretical probability that Team 1 wins the series.

        :param team_1_wins: Initial Team 1 win count. Defaults to self.team_1_wins.
        :param team_2_wins: Initial Team 2 win count. Defaults to self.team_2_wins.
        :return: Exact probability in [0, 1].
        """
        w1, w2 = self._resolve_wins(team_1_wins, team_2_wins)

        @lru_cache(maxsize=None)
        def _dp(s1: int, s2: int) -> float:
            if s1 >= self.series_wins_needed:
                return 1.0
            if s2 >= self.series_wins_needed:
                return 0.0
            p = self._win_prob(self.schedule[s1 + s2])
            return p * _dp(s1 + 1, s2) + (1.0 - p) * _dp(s1, s2 + 1)

        return _dp(w1, w2)
