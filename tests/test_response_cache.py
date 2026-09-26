import time

from llm_eval_router.config import CacheConfig, Config
from llm_eval_router.response_cache import ResponseCache, cache_key


def test_response_cache_round_trips_payload(tmp_path):
    cfg = Config(cache=CacheConfig(enabled=True, path=str(tmp_path / "cache.sqlite3")))
    cache = ResponseCache(cfg)
    key = cache_key([{"role": "user", "content": "hi"}], "m", {"temperature": 0})
    payload = {"id": "chatcmpl-test", "model": "auto"}

    cache.set(key, payload)

    assert cache.get(key) == payload


def test_response_cache_is_disabled_by_default(tmp_path):
    cfg = Config(cache=CacheConfig(enabled=False, path=str(tmp_path / "cache.sqlite3")))
    cache = ResponseCache(cfg)
    key = cache_key([], "m", {})

    cache.set(key, {"id": "ignored"})

    assert cache.get(key) is None


def test_response_cache_expires_and_clears(tmp_path):
    cfg = Config(cache=CacheConfig(enabled=True, path=str(tmp_path / "cache.sqlite3"), ttl_seconds=1))
    cache = ResponseCache(cfg)
    key = cache_key([], "m", {})
    cache.set(key, {"id": "old"})

    time.sleep(1.1)

    assert cache.get(key) is None
    cache.set(key, {"id": "new"})
    assert cache.stats()["entries"] == 1
    assert cache.clear() == 1
    assert cache.stats()["entries"] == 0
