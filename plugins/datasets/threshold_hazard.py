"""Classify daily DCCMS forecast values into configurable hazard levels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import xarray as xr

from .daily_forecast import DailyForecastPlugin, _DEFAULT_MAX_FORECAST_DAYS


class ThresholdHazardPlugin(DailyForecastPlugin):
    """Classify a forecast variable against three increasing warning levels."""

    def __init__(
        self,
        base_url: str,
        dataset: str,
        hazard_variable: str,
        thresholds: Sequence[float],
        direction: str,
        hazard_long_name: str | None = None,
        flag_meanings: str = "no_hazard be_aware be_prepared take_action",
        max_forecast_days: int = _DEFAULT_MAX_FORECAST_DAYS,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            base_url=base_url,
            dataset=dataset,
            max_forecast_days=max_forecast_days,
            **kwargs,
        )
        if len(thresholds) != 3:
            raise ValueError("thresholds must contain exactly three warning thresholds")
        self._thresholds = tuple(float(value) for value in thresholds)
        if direction == "above":
            valid_order = self._thresholds[0] < self._thresholds[1] < self._thresholds[2]
        elif direction == "below":
            valid_order = self._thresholds[0] > self._thresholds[1] > self._thresholds[2]
        else:
            raise ValueError("direction must be 'above' or 'below'")
        if not valid_order:
            raise ValueError(f"thresholds are not strictly ordered for direction={direction!r}")

        self._hazard_variable = hazard_variable
        self._direction = direction
        self._hazard_long_name = hazard_long_name
        self._flag_meanings = flag_meanings

    def fetch_period(self, period_id: str, bbox: list[float], **kwargs: Any) -> xr.Dataset:
        source = super().fetch_period(period_id, bbox, **kwargs)[self._variable]
        first, second, third = self._thresholds
        if self._direction == "above":
            hazard = xr.where(
                source >= third,
                3,
                xr.where(source >= second, 2, xr.where(source >= first, 1, 0)),
            )
        else:
            hazard = xr.where(
                source <= third,
                3,
                xr.where(source <= second, 2, xr.where(source <= first, 1, 0)),
            )
        hazard = hazard.where(source.notnull())
        hazard.attrs.update(
            units="1",
            long_name=self._hazard_long_name
            or f"{self._hazard_variable.replace('_', ' ').capitalize()} level",
            flag_values=[0, 1, 2, 3],
            flag_meanings=self._flag_meanings,
        )
        hazard.name = self._hazard_variable
        return hazard.to_dataset().load()
