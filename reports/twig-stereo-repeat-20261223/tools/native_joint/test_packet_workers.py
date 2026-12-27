import pytest
from .packet_workers import ordered_observer


@pytest.mark.parametrize('workers', [1, 2, 4])
def test_order_and_gaps(workers):
    starts = [0, 2, 4, 10, 12, 14, 16, 20, 24]
    with ordered_observer(lambda: lambda i: i+1, starts, workers, 2) as observe:
        assert [observe(i) for i in starts] == [i+1 for i in starts]


def test_bounded_and_exceptions():
    def factory():
        def observe(i):
            if i == 3:
                raise RuntimeError("frame")
            return i
        return observe
    with ordered_observer(factory, range(1_000_000), 2, 1) as observe:
        assert [observe(i) for i in range(3)] == [0, 1, 2]
        with pytest.raises(RuntimeError, match="frame"):
            observe(3)
    with ordered_observer(factory, [1, 2], 2) as observe:
        with pytest.raises(ValueError, match="order"):
            observe(2)
