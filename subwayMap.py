import util


class Map:
    def __init__(self, heuristic, states, travel, radius):
        """
          heuristic: a function heuristic(state, problem) -> float
                     (see subwayProblems.py)
          states: list of States from dataParser.parseTracts; states[i].id == i
          travel: dict (origin_id, dest_id) -> trips/day from dataParser.parseTrips
          radius: the max distance in km that can be reached from one tract by train
        """
        self.radius = radius
        self.heuristic = heuristic
        self.states = states
        self.travel = travel
        self.stateSuccessors = self.calculateSuccessors()
        self.tractRadius = self.radius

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

    def getSuccessors(self, state):
        """
          state: a State (one tract)
          radius: max distance in km

        Returns a list of all tracts within `radius` km of `state`,
        excluding `state` itself.
        """
        return self.stateSuccessors[state]

    def calculateSuccessors(self):
        successors = {}
        for curState in self.states:
            successors[curState] = [s for s in self.states
                                    if s.id != curState.id and util.distance(curState, s) <= self.radius]
        return successors
