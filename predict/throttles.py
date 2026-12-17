"""API throttles that keep their counters out of the data cache."""
from django.core.cache import caches
from rest_framework.throttling import AnonRateThrottle, UserRateThrottle


class _PagesCacheMixin:
    # Looked up per call: cache handles are per thread.
    @property
    def cache(self):
        return caches["pages"]


class AnonBurstThrottle(_PagesCacheMixin, AnonRateThrottle):
    pass


class UserBurstThrottle(_PagesCacheMixin, UserRateThrottle):
    pass
