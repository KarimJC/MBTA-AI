"""How much commuting time a subway line saves.

Without the line, every commuter walks straight from home to work. With it,
a commuter walks to a station, waits, rides along the track, and walks from
another station to work, but only if that beats walking. Each commuter uses
the pair of stations that makes the trip fastest, so adding a station can
never make anyone slower.

All times are in hours, so savings are person-hours per day.

The project's objective is the demand-weighted average travel time
(averageTravelMinutes). For a fixed demand matrix it equals
(totalWalkingHours - timeSaved) / totalTrips, so maximizing timeSaved and
minimizing the average pick the same line; searches use timeSaved because
it is additive per station.
"""

from functools import lru_cache

import numpy as np

import util
from state import State

WALK_SPEED_KMH = 3.0
TRAIN_SPEED_KMH = 20.0
WAIT_MINUTES = 5.0
DWELL_MINUTES = 0.5  # per intermediate stop the rider passes through


def getWalkingTimes(states: list[State], trips: dict[tuple[int, int], float], walking_speed: float) -> dict[
    tuple[int, int], float]:
    """
        Use in the beginning of a search problem

        states: list storing all states on the map
        trips: dictionary story each route (origin, dest) to the number of people who take that route
        walking_speed: average walking speed, typically 3 mph or 5 kmh

        Return dictionary mapping a route to the sum of walking time (# of people * time) on that route.
    """
    travel_times = {}
    for route in trips:
        origin = states[route[0]]
        dest = states[route[1]]
        time = util.distance(origin, dest) / walking_speed
        num_travel = trips[route]
        total_time = num_travel * time
        travel_times[route] = total_time

    return travel_times


def getMapWalkingTimeTotal(walkingTravelTime: dict[tuple[int, int], float]) -> float:
    """
        Use in the beginning of a search problem

        walkingTravelTime: the dictionary mapping a route to its total walking time, returned from getWalkingTimes()

        Returns a float of total walking time on the entire map, this is used in heuristics
    """
    total = 0.0
    for route in walkingTravelTime:
        total += walkingTravelTime[route]

    return total


class TravelTimeModel:
    def __init__(self, subwayMap, walkSpeedKmh=WALK_SPEED_KMH, trainSpeedKmh=TRAIN_SPEED_KMH,
                 waitMinutes=WAIT_MINUTES, dwellMinutes=DWELL_MINUTES, cacheSize=200_000):
        """
          subwayMap: a Map (subwayMap.py)
          walkSpeedKmh, trainSpeedKmh: speeds in km/h
          waitMinutes: wait for a train, once per trip
          dwellMinutes: time stopped at each intermediate station
          cacheSize: how many lines to remember scores for (A* rescores parents)
        """
        self.walkSpeedKmh = walkSpeedKmh
        self.trainSpeedKmh = trainSpeedKmh
        self.waitHours = waitMinutes / 60
        self.dwellHours = dwellMinutes / 60

        states = subwayMap.states
        travel = subwayMap.travel
        # Walking person-hours per route, and the total if everyone walks
        # (no line). No line can save more than totalWalkingHours.
        walkingTotals = getWalkingTimes(states, travel, walkSpeedKmh)
        self.totalWalkingHours = getMapWalkingTimeTotal(walkingTotals)

        # One array entry per route, so scoring a line is vectorized.
        routes = list(walkingTotals)
        self.origins = np.array([o for o, _ in routes], dtype=int)
        self.dests = np.array([d for _, d in routes], dtype=int)
        self.trips = np.array([travel[r] for r in routes], dtype=float)
        totals = np.array([walkingTotals[r] for r in routes], dtype=float)
        # Hours for one walker; routes with 0 trips contribute nothing either way.
        self.totalTrips = float(self.trips.sum())
        self.walkHours = np.divide(totals, self.trips, out=np.zeros_like(totals),
                                   where=self.trips > 0)
        self.coords = np.array([state.getLocation() for state in states], dtype=float)

        self.timeSaved = lru_cache(maxsize=cacheSize)(self._timeSaved)

    def _timeSaved(self, line):
        """
          line: an ordered tuple of States

        Returns person-hours per day saved by `line` compared with walking.
        A line with fewer than two stations saves nothing.
        """
        if len(line) < 2:
            return 0.0
        stations = self.coords[[station.id for station in line]]

        # walk[t, s]: hours to walk between tract t and station s.
        offsets = self.coords[:, None, :] - stations[None, :, :]
        walk = np.hypot(offsets[..., 0], offsets[..., 1]) / self.walkSpeedKmh

        # ride[b, a]: hours from boarding at station b to leaving at station a,
        # including the wait. Distance is measured along the track.
        segments = np.hypot(*np.diff(stations, axis=0).T)
        alongKm = np.concatenate(([0.0], np.cumsum(segments)))
        index = np.arange(len(line))
        stopsApart = np.abs(index[:, None] - index[None, :])
        ride = (self.waitHours
                + np.abs(alongKm[:, None] - alongKm[None, :]) / self.trainSpeedKmh
                + self.dwellHours * np.maximum(stopsApart - 1, 0))
        np.fill_diagonal(ride, np.inf)  # boarding and leaving at one station is no trip

        # Each commuter picks the best boarding and leaving stations, not just
        # the nearest ones. toWork[b, d]: best hours from boarding b to tract d.
        toWork = np.min(ride[:, :, None] + walk.T[None, :, :], axis=1)
        lineHours = np.min(walk[self.origins] + toWork[:, self.dests].T, axis=1)

        hours = np.minimum(self.walkHours, lineHours)
        return float(np.sum(self.trips * (self.walkHours - hours)))

    def marginalSaving(self, line, station):
        """
        Extra person-hours per day saved by adding `station` to the end of `line`.
        Never negative: commuters can ignore the new station.
        """
        return self.timeSaved(line + (station,)) - self.timeSaved(line)

    def unsavedHours(self, line):
        """
        Person-hours per day of walking that `line` does not save. Never negative.
        """
        return max(0.0, self.totalWalkingHours - self.timeSaved(line))

    def travelHours(self, line):
        """
        Person-hours per day all commuters spend travelling when `line` exists
        (each walks or rides, whichever is faster). With no line, this is
        totalWalkingHours.
        """
        return self.unsavedHours(line)

    def averageTravelMinutes(self, line=()):
        """
        The objective: average door-to-door travel time in minutes, weighted
        by demand (sum of trips * travel time / total trips). With no line
        (the default), the average time to walk. 0 when there are no trips.
        """
        if self.totalTrips <= 0:
            return 0.0
        return 60 * self.travelHours(tuple(line)) / self.totalTrips

    def shareOfWalking(self, hours):
        """
        `hours` as a share of totalWalkingHours (0 when nobody walks at all).
        """
        return hours / self.totalWalkingHours if self.totalWalkingHours > 0 else 0.0
