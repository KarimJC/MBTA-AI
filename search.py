import util


class SearchProblem:
    """
    The interface every search problem implements (an abstract class).
    SubwayLineProblem in subwayProblems.py is the concrete one.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        Returns a list of triples (successor, action, stepCost).
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
          actions: A list of actions to take

        Returns the total cost of a particular sequence of actions.
        """
        util.raiseNotDefined()


def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the
    nearest goal in the provided SearchProblem. This heuristic is trivial.
    """
    return 0


def greedySearch(problem: SearchProblem, heuristic=nullHeuristic):
    """
    Greedy best-first search: expand the node with the lowest heuristic(state, problem)
    first, ignoring the cost so far.
    """
    util.raiseNotDefined()


def uniformCostSearch(problem: SearchProblem):
    """
    Search the node of least total cost first.
    """
    util.raiseNotDefined()


def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """
    Search the node that has the lowest combined cost and heuristic first.
    """
    util.raiseNotDefined()


def beamSearch(problem: SearchProblem, heuristic=nullHeuristic, beamWidth=5):
    """
    Like greedySearch, but keep the `beamWidth` best partial lines at each
    step instead of one.
    """
    util.raiseNotDefined()


# Abbreviations
greedy = greedySearch
ucs = uniformCostSearch
astar = aStarSearch
beam = beamSearch
