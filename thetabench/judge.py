from .protocol import load, require


def once(path, obj):
    from records import write_json

    if path.exists():
        require(load(path) == obj, f"Existing result differs at {path}")
    else:
        write_json(path, obj)
