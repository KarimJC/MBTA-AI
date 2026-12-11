import util
from travelTimeModel import TravelTimeModel


class Map:
    def __init__(self, states, travel, radius):
        """
          states: list of States from dataParser.parseTracts; states[i].id == i
          travel: dict (origin_id, dest_id) -> trips/day from dataParser.parseTrips
          radius: tracts within this many km of each other count as nearby
                  (see getNearbyTracts); problems pick stations from these
        """
        self.radius = radius
        self.states = states
        self.travel = travel
        self.nearbyTracts = self.calculateNearbyTracts()
        self._travelModel = None

    @property
    def travelModel(self):
        """
        The TravelTimeModel for this map, with default speeds. Built on first
        use and shared by every problem and search on this map.
        """
        if self._travelModel is None:
            self._travelModel = TravelTimeModel(self)
        return self._travelModel

    def evaluateLine(self, line):
        """
          line: an ordered tuple of States

        Returns person-hours per day the line saves compared with everyone
        walking (see travelTimeModel.py). Higher is better.
        """
        return self.travelModel.timeSaved(tuple(line))

    def averageTravelMinutes(self, line=()):
        """
          line: an ordered tuple of States (empty: no line, everyone walks)

        Returns the demand-weighted average commute in minutes with `line`
        (see travelTimeModel.py). Lower is better.
        """
        return self.travelModel.averageTravelMinutes(tuple(line))

    def getState(self, stateId):
        """
        Returns the tract with id `stateId`.
        """
        return self.states[stateId]

    def getTrips(self, origin, dest):
        """
        Returns directed trips/day origin -> dest (0 if the pair is missing).
        """
        return self.travel.get((origin, dest), 0)

    def getTotalTrips(self, a, b):
        """
        Returns trips/day in both directions between tracts a and b.
        """
        return self.getTrips(a, b) + self.getTrips(b, a)

    def getNearbyTracts(self, state):
        """
          state: a State (one tract)

        Returns a list of all tracts within `radius` km of `state`,
        excluding `state` itself.
        """
        return self.nearbyTracts[state]

    def calculateNearbyTracts(self):
        """
        Returns a dict State -> list of tracts within `radius` km of it.
        Computed once in __init__.
        """
        nearby = {}
        for tract in self.states:
            nearby[tract] = [s for s in self.states
                             if s.id != tract.id and util.distance(tract, s) <= self.radius]
        return nearby
