"""Static file storage that never turns a missing asset into a page error."""
from whitenoise.storage import CompressedManifestStaticFilesStorage


class ForgivingManifestStaticFilesStorage(CompressedManifestStaticFilesStorage):
    """Hashed, compressed static files with a plain-URL fallback.

    After `collectstatic`, URLs carry content hashes so browsers fetch new CSS
    and JS after every deploy. A file that is missing from the manifest (not
    collected yet, as in tests, or referenced but absent) gets its plain
    /static/ URL instead of raising ValueError and failing the whole page.
    """

    manifest_strict = False

    def stored_name(self, name):
        try:
            return super().stored_name(name)
        except ValueError:
            return name
