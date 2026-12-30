"""Check the SO-101 native binding calls exercised by every differential test."""

import pytest

from shelf_search.robots.so101.runtime import so101_vamp

from .probe import Allocations


@pytest.fixture(scope="session")
def allocation_probe():
    return Allocations(so101_vamp._library())


@pytest.fixture(autouse=True)
def check_heap_requests(allocation_probe):
    allocation_probe.consume()
    yield
    assert allocation_probe.consume() == (0, 0)
