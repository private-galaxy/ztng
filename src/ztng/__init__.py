from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version('ztng')
except PackageNotFoundError:
    __version__ = 'unknown'
