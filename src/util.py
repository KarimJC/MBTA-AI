import sys
import heapq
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
        self.list.append(item)

    def pop(self):
        "Pop the most recently pushed item from the stack"
        return self.list.pop()

    def isEmpty(self):
        "Returns true if the stack is empty"
        return len(self.list) == 0


class Queue:
    "A container with a first-in-first-out (FIFO) queuing policy."

    def __init__(self):
        self.list = []

    def push(self, item):
        "Enqueue the 'item' into the queue"
        self.list.insert(0, item)

    def pop(self):
        "Dequeue the earliest enqueued item still in the queue."
        return self.list.pop()

    def isEmpty(self):
        "Returns true if the queue is empty"
        return len(self.list) == 0


class PriorityQueue:
    """
    Implements a priority queue data structure. Each inserted item
    has a priority associated with it and the client is usually interested
    in quick retrieval of the lowest-priority item in the queue.

    Items with equal priority come out in the order they were pushed
    (`count` breaks ties), so items themselves never need to be comparable.
    """

    def __init__(self):
        self.heap = []
        self.count = 0

    def push(self, item, priority):
        heapq.heappush(self.heap, (priority, self.count, item))
        self.count += 1

    def pop(self):
        (_, _, item) = heapq.heappop(self.heap)
        return item

    def isEmpty(self):
        return len(self.heap) == 0

    def update(self, item, priority):
        """
        If item already in priority queue with higher priority, update its
        priority and rebuild the heap. If item already in priority queue with
        equal or lower priority, do nothing. If item not in priority queue,
        do the same thing as self.push.
        """
        for index, (p, c, i) in enumerate(self.heap):
            if i == item:
                if p <= priority:
                    return
                self.heap[index] = (priority, c, item)
                heapq.heapify(self.heap)
                return
        self.push(item, priority)
