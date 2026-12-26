"""Developer testing utilities & built-in pytest plugin for Iris GUI automation."""

from iris.testing.fakes import (
    FakeDriver,
    FakeGrounder,
    FakeVisionProvider,
    fake_agent,
    make_test_screenshot,
)

__all__ = [
    "FakeDriver",
    "FakeGrounder",
    "FakeVisionProvider",
    "fake_agent",
    "make_test_screenshot",
]
