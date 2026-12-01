"""Writable application data is separate from the installed program."""
from pathlib import Path
import os

VERSION='2.8.7'
UPGRADE_CODE='{2E0A2F3A-905B-46F9-B184-FD1CA3AC3A75}'


def data_root():
    return Path(os.environ.get('LOCALAPPDATA',Path.home()/'.cache'))/'OIIAStudio'
