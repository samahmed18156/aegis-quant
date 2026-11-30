from aegis.engine import PinRateLimiter, RequestRateLimiter


def test_pin_lockout_is_isolated_per_client():
    limiter = PinRateLimiter(max_attempts=2, window_sec=60, lockout_sec=30)
    limiter.record_failure("client-a")
    limiter.record_failure("client-a")

    assert limiter.is_locked("client-a")
    assert not limiter.is_locked("client-b")
    limiter.reset("client-a")
    assert not limiter.is_locked("client-a")


def test_request_limiter_rejects_over_limit_and_bounds_clients():
    limiter = RequestRateLimiter(per_minute=2, max_clients=2)
    assert limiter.allow("client-a")
    assert limiter.allow("client-a")
    assert not limiter.allow("client-a")
    assert limiter.allow("client-b")
    assert not limiter.allow("client-c")
    assert len(limiter._hits) <= 2
