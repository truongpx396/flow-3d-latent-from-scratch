# GENERATED from chapters/ch16_clean_mesh/main.py: edit the chapter, not this file.
"""Library code from chapters/ch16_clean_mesh. Its page explains every line."""

import numpy as np

from flow3d.core.conventions import Mesh

WAYS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)


def neighbor_pairs(faces: np.ndarray) -> np.ndarray:
    """All pairs of triangles that share an edge, (count, 2)."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    order = np.lexsort(edges.T)
    same = (edges[order[1:]] == edges[order[:-1]]).all(axis=1)
    return np.stack([order[:-1][same], order[1:][same]], axis=1) % len(faces)


def find_charts(mesh: Mesh, rounds: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The direction (0 to 5) and the chart number of every triangle."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    p, q = neighbor_pairs(mesh.faces).T
    fits = normal @ WAYS.T
    way = fits.argmax(axis=1)
    for _ in range(rounds):  # follow the neighbors, when the direction still fits well
        votes = np.where(fits > 0.5, 0.5 * fits, -9.0)
        np.add.at(votes, (p, way[q]), 1.0)
        np.add.at(votes, (q, way[p]), 1.0)
        way = votes.argmax(axis=1)
    joined = way[p] == way[q]
    p, q, chart = p[joined], q[joined], np.arange(len(mesh.faces))
    while (chart[p] != chart[q]).any():  # the smallest number spreads through each chart
        low = np.minimum(chart[p], chart[q])
        for side in (p, q):
            np.minimum.at(chart, chart[side].copy(), low)
        chart = chart[chart]
    return way, np.unique(chart, return_inverse=True)[1]


def pack(sizes: np.ndarray, size: int, gap: int = 6) -> tuple[np.ndarray, float]:
    """Places (count, 2) for rectangles in a square picture, and the scale in pixels."""
    order = np.argsort(-sizes[:, 1])

    def shelves(scale: float) -> np.ndarray | None:
        """Places in rows from top to bottom, or None when it does not fit."""
        places, x, y, tall = np.zeros_like(sizes), 0.0, 0.0, 0.0
        for i in order:
            wide, high = sizes[i] * scale + gap
            if x + wide > size:  # the row is full: start the next one
                x, y, tall = 0.0, y + tall, 0.0
            places[i] = x, y
            x, tall = x + wide, max(tall, high)
            if x > size or y + tall > size:
                return None
        return places

    low, high = 0.0, size / sizes.max()
    for _ in range(18):
        middle = (low + high) / 2
        low, high = (low, middle) if shelves(middle) is None else (middle, high)
    return shelves(low) + gap / 2, low


def unwrap(mesh: Mesh, size: int = 1024) -> tuple[np.ndarray, int]:
    """The place of every corner in the picture, (triangles, 3, 2) from 0 to 1. Also the charts."""
    way, chart = find_charts(mesh)
    axes = np.array([[2, 1], [0, 2], [0, 1]])[way // 2]  # the two directions that stay
    flat = np.take_along_axis(mesh.vertices[mesh.faces], axes[:, None], axis=2)
    count = chart.max() + 1
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, chart, flat.min(axis=1))
    np.maximum.at(high, chart, flat.max(axis=1))
    lying = (high - low)[:, 1] > (high - low)[:, 0]  # turn tall charts on their side
    flat = np.where(lying[chart][:, None, None], (flat - low[chart][:, None])[..., ::-1],
                    flat - low[chart][:, None])  # fmt: skip
    sizes = np.where(lying[:, None], (high - low)[:, ::-1], high - low)
    places, scale = pack(sizes, size)
    return (flat * scale + places[chart][:, None]) / size, int(count)


def unwrap_with_xatlas(mesh: Mesh, size: int = 1024) -> tuple[np.ndarray, int]:
    """The same answer from the tool xatlas, which must be installed."""
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    options = xatlas.PackOptions()
    options.resolution, options.padding = size, 4
    atlas.generate(pack_options=options)
    _, corners, places = atlas[0]
    return np.asarray(places)[np.asarray(corners).astype(np.int64)], atlas.chart_count
