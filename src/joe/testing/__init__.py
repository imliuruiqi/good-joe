"""Developer testing utilities & built-in pytest plugin for Joe GUI automation."""

from joe.testing.fakes import (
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
