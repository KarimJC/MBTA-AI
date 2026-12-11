from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    """
    A single tract, as read from one row of districts.csv.

    Frozen so it is hashable: States can go in explored sets and dict keys,
    and a tuple of States (a partial line) is itself a valid search state.
    """

    id: int
    name: str
    x: float
    y: float

    def getLocation(self):
        """
        Returns (x, y) in km.
        """
        return (self.x, self.y)

    def __str__(self):
        return f"{self.name} (#{self.id})"
