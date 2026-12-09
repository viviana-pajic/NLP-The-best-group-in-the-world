"""Network boundary shared by the graph and optional services."""
from os import getenv
from urllib.parse import urlparse


def offline_enabled():
    return getenv("FLAVOR_OFFLINE", "").casefold() in {"1", "true"}


def is_loopback(url):
    return urlparse(url).hostname in {"127.0.0.1", "::1", "localhost"}
