#pragma once
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

namespace planarTriangulation {
__device__ inline double2 projectPoint(const double3 &p, uint32_t axis) {
  return axis == 0   ? make_double2(p.y, p.z)
         : axis == 1 ? make_double2(p.x, p.z)
                     : make_double2(p.x, p.y);
}
__device__ inline double cross2(const double2 &a, const double2 &b,
                                const double2 &c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}
__device__ inline double loopArea(
    uint32_t begin,
    uint32_t end,
    const double3* p,
    uint32_t axis) {

    if (end - begin < 3u)
        return 0.0;

    const double2 origin = projectPoint(p[begin], axis);

    double area = 0.0;

    for (uint32_t i = begin + 1u; i + 1u < end; ++i) {
        area += cross2(
            origin,
            projectPoint(p[i], axis),
            projectPoint(p[i + 1u], axis));
    }

    return 0.5 * area;
}
__device__ inline bool pointInLoop(uint32_t begin, uint32_t end,
                                   const double2 &t, const double3 *p,
                                   uint32_t axis) {
  bool in = false;
  for (uint32_t i = begin; i < end; ++i) {
    uint32_t j = i + 1 < end ? i + 1 : begin;
    double2 a = projectPoint(p[i], axis), b = projectPoint(p[j], axis);
    if ((a.y > t.y) != (b.y > t.y)) {
      double x = a.x + (t.y - a.y) * (b.x - a.x) / (b.y - a.y);
      if (t.x < x)
        in = !in;
    }
  }
  return in;
}
__device__ inline bool onSegment(const double2 &a, const double2 &b,
                                 const double2 &p) {
  return fmin(a.x, b.x) <= p.x && p.x <= fmax(a.x, b.x) &&
         fmin(a.y, b.y) <= p.y && p.y <= fmax(a.y, b.y);
}
__device__ inline bool segmentsIntersect(uint32_t a, uint32_t b, uint32_t c,
                                         uint32_t d, const double3 *p,
                                         uint32_t axis) {
  double2 pa = projectPoint(p[a], axis), pb = projectPoint(p[b], axis),
          pc = projectPoint(p[c], axis), pd = projectPoint(p[d], axis);
  double x = cross2(pa, pb, pc), y = cross2(pa, pb, pd), z = cross2(pc, pd, pa),
         w = cross2(pc, pd, pb);
  if (((x > 0 && y < 0) || (x < 0 && y > 0)) &&
      ((z > 0 && w < 0) || (z < 0 && w > 0)))
    return true;
  return (x == 0 && onSegment(pa, pb, pc)) ||
         (y == 0 && onSegment(pa, pb, pd)) ||
         (z == 0 && onSegment(pc, pd, pa)) || (w == 0 && onSegment(pc, pd, pb));
}
__device__ inline uint32_t ringPoint(uint32_t begin, uint32_t anchor,
                                     uint32_t count, uint32_t offset,
                                     bool reverse) {
  int64_t i = int64_t(anchor - begin) + (reverse ? -1 : 1) * int64_t(offset);
  i %= int64_t(count);
  if (i < 0)
    i += count;
  return begin + uint32_t(i);
}
__device__ inline uint32_t loopEnd(uint32_t l, const uint32_t *offsets,
                                   const uint32_t *counts) {
  return counts ? offsets[l] + counts[l] : offsets[l + 1];
}
__device__ inline bool classifyLoops(uint32_t lb, uint32_t le,
                                     const uint32_t *offsets,
                                     const uint32_t *counts,
                                     const double3 *points, uint32_t axis,
                                     double *areas, int32_t *parents,
                                     uint32_t outputBase = UINT32_MAX) {
  uint32_t base = outputBase == UINT32_MAX ? lb : outputBase;
  for (uint32_t l = lb; l < le; ++l)
    areas[l - base] =
        loopArea(offsets[l], loopEnd(l, offsets, counts), points, axis);
  for (uint32_t l = lb; l < le; ++l) {
    uint32_t begin = offsets[l], end = loopEnd(l, offsets, counts);
    if (begin >= end)
      return false;
    double2 probe = projectPoint(points[begin], axis);
    double area = fabs(areas[l - base]), best = 1e300;
    int32_t parent = -1;
    for (uint32_t q = lb; q < le; ++q) {
      if (q == l)
        continue;
      double qa = fabs(areas[q - base]);
      if (qa <= area)
        continue;
      if (pointInLoop(offsets[q], loopEnd(q, offsets, counts), probe, points,
                      axis) &&
          qa < best) {
        best = qa;
        parent = int32_t(q);
      }
    }
    parents[l - base] = parent;
  }
  return true;
}
__device__ inline bool insertHole(uint32_t *work, uint32_t &n, uint32_t hb,
                                  uint32_t he, uint32_t ob, uint32_t oe,
                                  bool reverse, const uint32_t *offsets,
                                  const uint32_t *counts, uint32_t lb,
                                  uint32_t le, uint32_t outer, uint32_t hole,
                                  const double3 *points, uint32_t axis) {
  uint32_t hn = he - hb, anchor = hb;
  double maxx = projectPoint(points[hb], axis).x;
  for (uint32_t i = hb + 1; i < he; ++i) {
    double x = projectPoint(points[i], axis).x;
    if (x > maxx) {
      maxx = x;
      anchor = i;
    }
  }
  if (!pointInLoop(ob, oe, projectPoint(points[anchor], axis), points, axis))
    return false;
  uint32_t slot = UINT_MAX, candidate = UINT_MAX;
  double best = 0;
  for (uint32_t s = 0; s < n; ++s) {
    uint32_t c = work[s];
    if (c == anchor)
      continue;
    bool visible = true;
    for (uint32_t e = 0; e < n && visible; ++e) {
      uint32_t en = e + 1 < n ? e + 1 : 0;
      if (e == s || en == s)
        continue;
      if (segmentsIntersect(anchor, c, work[e], work[en], points, axis))
        visible = false;
    }
    for (uint32_t e = 0; e < hn && visible; ++e) {
      uint32_t a = ringPoint(hb, anchor, hn, e, reverse),
               b = ringPoint(hb, anchor, hn, e + 1, reverse);
      if (a != anchor && b != anchor &&
          segmentsIntersect(anchor, c, a, b, points, axis))
        visible = false;
    }
    for (uint32_t q = lb; q < le && visible; ++q) {
      if (q == outer || q == hole)
        continue;
      uint32_t qb = offsets[q], qe = loopEnd(q, offsets, counts);
      for (uint32_t e = qb; e < qe && visible; ++e) {
        uint32_t en = e + 1 < qe ? e + 1 : qb;
        if (segmentsIntersect(anchor, c, e, en, points, axis))
          visible = false;
      }
    }
    if (!visible)
      continue;
    double2 a = projectPoint(points[anchor], axis),
            b = projectPoint(points[c], axis),
            mid = make_double2((a.x + b.x) * .5, (a.y + b.y) * .5);
    if (!pointInLoop(ob, oe, mid, points, axis))
      continue;
    double dx = a.x - b.x, dy = a.y - b.y, d = dx * dx + dy * dy;
    if (slot == UINT_MAX || d < best) {
      slot = s;
      candidate = c;
      best = d;
    }
  }
  if (slot == UINT_MAX)
    return false;
  uint32_t inserted = hn + 2;
  for (uint32_t i = n; i-- > slot + 1;)
    work[i + inserted] = work[i];
  uint32_t w = slot + 1;
  work[w++] = anchor;
  for (uint32_t k = 1; k < hn; ++k)
    work[w++] = ringPoint(hb, anchor, hn, k, reverse);
  work[w++] = anchor;
  work[w++] = candidate;
  n += inserted;
  return true;
}
template <typename EmitTriangle>
__device__ inline bool
triangulate(uint32_t *work, uint32_t n, const double3 *points, uint32_t axis,
            double tolerance, double &area, EmitTriangle emit) {
  uint32_t left = n;
  while (left > 3) {
    bool clipped = false;
    for (uint32_t i = 0; i < left; ++i) {
      uint32_t p = (i + left - 1) % left, q = (i + 1) % left, a = work[p],
               b = work[i], c = work[q];
      double2 pa = projectPoint(points[a], axis),
              pb = projectPoint(points[b], axis),
              pc = projectPoint(points[c], axis);
      double a2 = cross2(pa, pb, pc);
      if (a2 <= 0)
        continue;
      bool contains = false;
      for (uint32_t k = 0; k < left; ++k) {
        if (k == p || k == i || k == q)
          continue;
        uint32_t v = work[k];
        if (v == a || v == b || v == c)
          continue;
        double2 x = projectPoint(points[v], axis);
        if (cross2(pa, pb, x) >= 0 && cross2(pb, pc, x) >= 0 &&
            cross2(pc, pa, x) >= 0) {
          contains = true;
          break;
        }
      }
      if (contains)
        continue;
      emit(a, b, c);
      area += .5 * a2;
      for (uint32_t j = i; j + 1 < left; ++j)
        work[j] = work[j + 1];
      --left;
      clipped = true;
      break;
    }
    if (!clipped)
      return false;
  }
  double a2 = cross2(projectPoint(points[work[0]], axis),
                     projectPoint(points[work[1]], axis),
                     projectPoint(points[work[2]], axis));
  if (.5 * a2 > tolerance) {
    emit(work[0], work[1], work[2]);
    area += .5 * a2;
  }
  return true;
}
} // namespace planarTriangulation
