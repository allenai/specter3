"""``specter3-datasets``: download the SPECTER3 data release and rebuild its ids-only parts.

Hosted parts are downloaded from the release (a Hugging Face dataset repository)
and checked against its sha256 manifest. Parts whose text cannot be
redistributed ship as ids, labels and text hashes; their adapters rebuild the
text from the upstream providers and check every hash.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("specter3")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0+source"
