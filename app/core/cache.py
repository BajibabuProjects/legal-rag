import hashlib
import json
import logging

from redis import Redis
from redis.exceptions import RedisError

from app.config import settings

logger = logging.getLogger(__name__)


class CacheManager:
    def __init__(self):
        self.client = Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
            max_connections=50,
        )

    def generate_key(self, namespace, **params):
        payload = json.dumps(params, sort_keys=True, ensure_ascii=False)

        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

        return f"legalrag:{settings.cache_version}:" f"{namespace}:{digest}"

    def get(self, key):
        if not settings.cache_enabled:
            return None

        try:

            value = self.client.get(key)

            if value is None:
                logger.info("Cache MISS: %s", key)
                return None

            logger.info("Cache HIT: %s", key)
            return json.loads(value)

        except (RedisError, ValueError) as exc:

            logger.warning("Cache read failed: %s", exc)

            return None

    def set(self, key, value, ttl):

        if not settings.cache_enabled:
            return False

        try:

            serialized = json.dumps(value, ensure_ascii=False)

            return self.client.set(key, serialized, ex=ttl)

        except (RedisError, TypeError, ValueError) as exc:

            logger.warning("Cache write failed: %s", exc)

            return False

    def delete(self, key):

        try:
            return self.client.delete(key)

        except RedisError as exc:

            logger.warning("Cache delete failed: %s", exc)

            return 0

    def health_check(self):

        try:
            return self.client.ping()

        except RedisError:
            return False

    def close(self):
        self.client.close()


cache = CacheManager()
