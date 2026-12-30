"""Check the original 1.0 registration anchor and the distributed runtime."""
from ..protocol import ROOT, require, sha
from ..v7.package import build


def release():
    build()
    require(sha(ROOT / "thetabench/v10/manifest.sha256") ==
            "ef99caeb608cc8e99e81143bc3c7bf7e3ec8a2d7e5f7e1e010945c0188f706aa",
            "Changed v1.0 registration anchor")
