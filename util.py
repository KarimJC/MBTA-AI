import sys
import inspect
import math

from state import State


def raiseNotDefined():
    fileName = inspect.stack()[1][1]
    line = inspect.stack()[1][2]
    method = inspect.stack()[1][3]

    print("*** Method not implemented: %s at line %s of %s" % (method, line, fileName))
    sys.exit(1)


"""
 Distance functions
"""


def distance(a: State, b: State):
    """
        a, b: State

    Returns the straight-line (Euclidean) distance between two tracts, in km.
    """
    ax, ay = a.getLocation()
    bx, by = b.getLocation()
    return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2)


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
        time = distance(origin, dest) / walking_speed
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


def lineLength(stations):
    """
      stations: an ordered sequence of States

    Returns the total track length of a line visiting `stations` in order, in km.
    """
    return sum(distance(a, b) for a, b in zip(stations, stations[1:]))

def turn_degrees(previous: State, station: State, following: State) -> float:
    """Return the change from incoming to outgoing heading in degrees (absolute value)."""
    incoming_x = station.x - previous.x
    incoming_y = station.y - previous.y
    outgoing_x = following.x - station.x
    outgoing_y = following.y - station.y
    cross = incoming_x * outgoing_y - incoming_y * outgoing_x
    dot = incoming_x * outgoing_x + incoming_y * outgoing_y
    return math.degrees(math.atan2(abs(cross), dot))


"""
 Data structures useful for implementing search algorithms.
"""


class Stack:
    "A container with a last-in-first-out (LIFO) queuing policy."

    def __init__(self):
        self.list = []

    def push(self, item):
        "Push 'item' onto the stack"
        raiseNotDefined()

    def pop(self):
        "Pop the most recently pushed item from the stack"
        raiseNotDefined()

    def isEmpty(self):
        "Returns true if the stack is empty"
        raiseNotDefined()


class Queue:
    "A container with a first-in-first-out (FIFO) queuing policy."

    def __init__(self):
        self.list = []

    def push(self, item):
        "Enqueue the 'item' into the queue"
        raiseNotDefined()

    def pop(self):
        "Dequeue the earliest enqueued item still in the queue."
        raiseNotDefined()

    def isEmpty(self):
        "Returns true if the queue is empty"
        raiseNotDefined()


class PriorityQueue:
    """
    Implements a priority queue data structure. Each inserted item
    has a priority associated with it and the client is usually interested
    in quick retrieval of the lowest-priority item in the queue.
    """

    def __init__(self):
        self.heap = []
        self.count = 0

    def push(self, item, priority):
        raiseNotDefined()

    def pop(self):
        raiseNotDefined()

    def isEmpty(self):
        raiseNotDefined()

    def update(self, item, priority):
        """
        If item already in priority queue with higher priority, update its
        priority and rebuild the heap. If item already in priority queue with
        equal or lower priority, do nothing. If item not in priority queue,
        do the same thing as self.push.
        """
        raiseNotDefined()
