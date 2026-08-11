"""CSP-Seg: CTU-enhanced histopathology segmentation."""

__all__ = ["CSPSeg"]


def __getattr__(name):
    """Load the large model dependency only when the model API is requested."""
    if name == "CSPSeg":
        from .model import CSPSeg

        return CSPSeg
    raise AttributeError(name)
