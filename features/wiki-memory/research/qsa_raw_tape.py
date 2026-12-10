"""Read the bounded native QSA raw tape; reject incomplete/ambiguous inputs."""
import struct

import numpy as np


HEADER = struct.Struct("<7I2f")
MAGIC = 0x31515357


def read_tape(stream, *, count, layers, start=0):
    """Return original raw rows and norms in the engine's declared layer order."""
    layers = tuple(layers)
    if (not layers or len(set(layers)) != len(layers) or type(start) is not int
            or type(count) is not int or not 0 <= start < count <= 32768):
        raise ValueError("invalid requested QSA tape geometry")
    parts = {layer: [] for layer in layers}
    norms = {}
    next_row = dict.fromkeys(layers, start)
    geometry = None
    while header := stream.read(HEADER.size):
        if len(header) != HEADER.size:
            raise ValueError("truncated QSA tape record")
        magic, layer, start, n, dim, ratio, rotary, theta, eps = HEADER.unpack(header)
        if (magic != MAGIC or layer not in parts or start != next_row[layer] or
                not 0 < n <= count - start or not 1 <= dim <= 4096 or
                not 0 < ratio <= 256 or not 0 < rotary <= dim or rotary % 2 or
                not 0 < theta <= 1 or not np.isfinite(eps) or eps <= 0):
            raise ValueError("bad or out-of-order QSA tape record")
        new_geometry = dim, ratio, rotary, theta, eps
        if geometry is not None and geometry != new_geometry:
            raise ValueError("QSA tape geometry changed")
        geometry = new_geometry
        size = (n + 1) * dim * 4
        payload = stream.read(size)
        if len(payload) != size:
            raise ValueError("truncated QSA tape projection")
        data = np.frombuffer(payload, "<f4").reshape(n + 1, dim)
        if not np.isfinite(data).all():
            raise ValueError("nonfinite QSA tape projection")
        prior = norms.setdefault(layer, data[0])
        if not np.array_equal(prior, data[0]):
            raise ValueError("QSA tape norm changed")
        parts[layer].append(data[1:])
        next_row[layer] += n
    if any(n != count for n in next_row.values()):
        raise ValueError("incomplete QSA tape")
    return (np.stack([np.concatenate(parts[layer]) for layer in layers]),
            np.stack([norms[layer] for layer in layers]), geometry)
