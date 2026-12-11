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
