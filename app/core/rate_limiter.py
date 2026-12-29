import logging
import math
import time

from fastapi import HTTPException, Request
from redis.exceptions import RedisError

from app.config import settings
from app.core.cache import cache

logger = logging.getLogger(__name__)


RATE_LIMIT_SCRIPT = """
local count = redis.call('INCR', KEYS[1])

if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end

return count
"""


def check_rate_limit(request: Request):

    if not settings.rate_limit_enabled:
        return

    client_id = request.client.host if request.client else "unknown"

    window_seconds = settings.rate_limit_window_seconds

    current_time = time.time()

    window_id = int(current_time // window_seconds)

    retry_after = max(1, math.ceil((window_id + 1) * window_seconds - current_time))

    key = cache.generate_key("rate-limit", client_id=client_id, window_id=window_id)

    try:

        count = cache.client.eval(RATE_LIMIT_SCRIPT, 1, key, window_seconds)

    except RedisError:

        logger.exception("Rate limiter unavailable")

        raise HTTPException(status_code=503, detail="Service temporarily unavailable")

    if count > settings.rate_limit_requests:

        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )
