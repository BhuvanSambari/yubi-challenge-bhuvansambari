import warnings
from pathlib import Path

import pytest

from bondval.data import load_market
from simulator.market import MarketConfig, write_market

warnings.filterwarnings("ignore", category=RuntimeWarning)

SMALL = dict(n_issuers=100, n_bonds=380, n_days=400, shock_day=330)


@pytest.fixture(scope="session")
def small_world(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("world")
    write_market(MarketConfig(seed=7, **SMALL), out)
    return out


@pytest.fixture(scope="session")
def small_md(small_world):
    return load_market(small_world)


@pytest.fixture(scope="session")
def small_engine(small_md):
    from bondval.pipeline import fit_engine, load_protocol

    return fit_engine(small_md, load_protocol()["split"], seed=0)
