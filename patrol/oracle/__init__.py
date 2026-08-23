"""Affinity oracles for the PATROL active-learning loop."""
from patrol.oracle.base import AbstractOracle
from patrol.oracle.mock import MockOracle
from patrol.oracle.csv_oracle import CSVFileOracle

__all__ = ["AbstractOracle", "MockOracle", "CSVFileOracle"]
