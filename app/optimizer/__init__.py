def __getattr__(name):
    import importlib
    if name in ("dedup", "sliding_window", "pipeline"):
        mod = importlib.import_module(f"app.optimizer.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'app.optimizer' has no attribute {name!r}")

__all__ = ["dedup", "sliding_window", "pipeline"]
