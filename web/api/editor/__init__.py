"""Local, single-operator clip editor for the Docker dashboard."""
import os


def enabled():
    return os.getenv("OSC_WEB_EDITOR") == "1"


def offline():
    return os.getenv("OSC_OFFLINE") == "1"
