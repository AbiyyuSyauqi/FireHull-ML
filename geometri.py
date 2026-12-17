from math import atan2, hypot, fsum
from time import perf_counter_ns
import tracemalloc
from dataclasses import dataclass
from pyproj import Transformer

EPS = 1e-9
PROYEKSI = '+proj=laea +lat_0=1 +lon_0=114 +datum=WGS84 +units=m +no_defs'
FORWARD = Transformer.from_crs('EPSG:4326', PROYEKSI, always_xy=True)
INVERSE = Transformer.from_crs(PROYEKSI, 'EPSG:4326', always_xy=True)


def proyeksi(lon, lat):
    x, y = FORWARD.transform(list(lon), list(lat))
    return [(a/1000, b/1000) for a, b in zip(x, y)]


def geografis(points):
    return [INVERSE.transform(x*1000, y*1000) for x, y in points]


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def urutkan(points):
    p = sorted(set(points))
    if len(p) < 3:
        return p
    cx = sum(x for x, y in p)/len(p)
    cy = sum(y for x, y in p)/len(p)
    p.sort(key=lambda a: atan2(a[1]-cy, a[0]-cx))
    i = p.index(min(p))
    return p[i:] + p[:i]


@dataclass
class Hasil:
    vertex: list
    operasi: int
    ms: float

    @property
    def luas(self):
        p = self.vertex
        return abs(fsum(a[0]*b[1]-a[1]*b[0] for a, b in zip(p, p[1:]+p[:1])))/2 if len(p) >= 3 else 0.0

    @property
    def perimeter(self):
        p = self.vertex
        return fsum(hypot(a[0]-b[0], a[1]-b[1]) for a, b in zip(p, p[1:]+p[:1])) if len(p) >= 3 else 0.0


def brute_force(points):
    start = perf_counter_ns()
    p = sorted(set(points))
    operasi = 0
    if len(p) <= 2:
        return Hasil(p, 0, (perf_counter_ns()-start)/1e6)
    hull = set()
    for i, a in enumerate(p[:-1]):
        for b in p[i+1:]:
            positif = negatif = False
            for c in p:
                if c == a or c == b:
                    continue
                d = cross(a, b, c)
                operasi += 1
                if d > EPS:
                    positif = True
                elif d < -EPS:
                    negatif = True
                elif (c[0]-a[0])*(c[0]-b[0])+(c[1]-a[1])*(c[1]-b[1]) > EPS:
                    break
                if positif and negatif:
                    break
            else:
                hull.update((a, b))
    return Hasil(urutkan(hull), operasi, (perf_counter_ns()-start)/1e6)


def quickhull(points):
    start = perf_counter_ns()
    p = sorted(set(points))
    operasi = 0

    def orientasi(a, b, c):
        nonlocal operasi
        operasi += 1
        return cross(a, b, c)

    if len(p) <= 2:
        return Hasil(p, 0, (perf_counter_ns()-start)/1e6)
    a, b = p[0], p[-1]
    kiri, kanan = [], []
    for c in p[1:-1]:
        d = orientasi(a, b, c)
        if d > EPS:
            kiri.append(c)
        elif d < -EPS:
            kanan.append(c)
    hull = {a, b}
    stack = [(a, b, kiri), (b, a, kanan)]
    while stack:
        a, b, kandidat = stack.pop()
        if not kandidat:
            continue
        c = max(kandidat, key=lambda q: (orientasi(a, b, q), q))
        hull.add(c)
        kiri, kanan = [], []
        for q in kandidat:
            if q == c:
                continue
            if orientasi(a, c, q) > EPS:
                kiri.append(q)
            elif orientasi(c, b, q) > EPS:
                kanan.append(q)
        stack.extend([(a, c, kiri), (c, b, kanan)])
    return Hasil(urutkan(hull), operasi, (perf_counter_ns()-start)/1e6)


def memori_puncak(algoritma, points):
    tracemalloc.start()
    try:
        algoritma(points)
        return tracemalloc.get_traced_memory()[1] / 1024
    finally:
        tracemalloc.stop()
