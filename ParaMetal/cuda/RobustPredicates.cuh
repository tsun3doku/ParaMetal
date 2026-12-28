#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace cudaRobust {

inline constexpr double Determinant4x4ErrorBound = 3.5e-15;

struct PredicateResult {
    double value = 0.0;
    double errorBound = 0.0;
};

template <class T>
__host__ __device__ inline PredicateResult determinant4x4FilteredDouble(T p0, T p1, T p2, T equation) {
    const double p0x = double(p0.x), p0y = double(p0.y), p0z = double(p0.z), p0w = double(p0.w);
    const double p1x = double(p1.x), p1y = double(p1.y), p1z = double(p1.z), p1w = double(p1.w);
    const double p2x = double(p2.x), p2y = double(p2.y), p2z = double(p2.z), p2w = double(p2.w);
    const double eqx = double(equation.x), eqy = double(equation.y), eqz = double(equation.z), eqw = double(equation.w);

    const double m12a = p1x * p0y, m12b = -p0x * p1y;
    const double m13a = p2x * p0y, m13b = -p0x * p2y;
    const double m14a = eqx * p0y, m14b = -p0x * eqy;
    const double m23a = p2x * p1y, m23b = -p1x * p2y;
    const double m24a = eqx * p1y, m24b = -p1x * eqy;
    const double m34a = eqx * p2y, m34b = -p2x * eqy;

    const double M12 = fabs(m12a) + fabs(m12b);
    const double M13 = fabs(m13a) + fabs(m13b);
    const double M14 = fabs(m14a) + fabs(m14b);
    const double M23 = fabs(m23a) + fabs(m23b);
    const double M24 = fabs(m24a) + fabs(m24b);
    const double M34 = fabs(m34a) + fabs(m34b);

    const double m12 = m12a + m12b, m13 = m13a + m13b, m14 = m14a + m14b;
    const double m23 = m23a + m23b, m24 = m24a + m24b, m34 = m34a + m34b;

    const double m123 = m23 * p0z - m13 * p1z + m12 * p2z;
    const double m124 = m24 * p0z - m14 * p1z + m12 * eqz;
    const double m134 = m34 * p0z - m14 * p2z + m13 * eqz;
    const double m234 = m34 * p1z - m24 * p2z + m23 * eqz;

    const double M123 = M23 * fabs(p0z) + M13 * fabs(p1z) + M12 * fabs(p2z);
    const double M124 = M24 * fabs(p0z) + M14 * fabs(p1z) + M12 * fabs(eqz);
    const double M134 = M34 * fabs(p0z) + M14 * fabs(p2z) + M13 * fabs(eqz);
    const double M234 = M34 * fabs(p1z) + M24 * fabs(p2z) + M23 * fabs(eqz);

    const double permanent = M234 * fabs(p0w) + M134 * fabs(p1w) + M124 * fabs(p2w) + M123 * fabs(eqw);
    const double det = m234 * p0w - m134 * p1w + m124 * p2w - m123 * eqw;

    return { det, permanent * Determinant4x4ErrorBound };
}

struct VertexPredicate {
    double4 cofactors;
    double4 permanents;
};

__host__ __device__ inline double2 predicateMinor2(
    double a, double b,
    double c, double d) {

    const double u = a * d;
    const double v = b * c;

    return make_double2(
        u - v,
        fabs(u) + fabs(v));
}

__host__ __device__ inline double2 predicateMinor3(
    double a, double b, double c,
    double2 m0, double2 m1, double2 m2) {

    return make_double2(
        a * m0.x - b * m1.x + c * m2.x,
        fabs(a) * m0.y +
        fabs(b) * m1.y +
        fabs(c) * m2.y);
}

__host__ __device__ inline VertexPredicate buildVertexPredicate(
    double4 p0, double4 p1, double4 p2) {

    const double2 xy = predicateMinor2(
        p1.x, p1.y, p2.x, p2.y);
    const double2 xz = predicateMinor2(
        p1.x, p1.z, p2.x, p2.z);
    const double2 xw = predicateMinor2(
        p1.x, p1.w, p2.x, p2.w);
    const double2 yz = predicateMinor2(
        p1.y, p1.z, p2.y, p2.z);
    const double2 yw = predicateMinor2(
        p1.y, p1.w, p2.y, p2.w);
    const double2 zw = predicateMinor2(
        p1.z, p1.w, p2.z, p2.w);

    const double2 x = predicateMinor3(
        p0.y, p0.z, p0.w, zw, yw, yz);
    const double2 y = predicateMinor3(
        p0.x, p0.z, p0.w, zw, xw, xz);
    const double2 z = predicateMinor3(
        p0.x, p0.y, p0.w, yw, xw, xy);
    const double2 w = predicateMinor3(
        p0.x, p0.y, p0.z, yz, xz, xy);

    return {
        make_double4(-x.x, y.x, -z.x, w.x),
        make_double4(x.y, y.y, z.y, w.y)
    };
}

__host__ __device__ inline PredicateResult evaluateVertexPredicate(
    const VertexPredicate& predicate,
    double4 cut) {

    const double4 c = predicate.cofactors;
    const double4 m = predicate.permanents;

    const double det =
        c.x * cut.x +
        c.y * cut.y +
        c.z * cut.z +
        c.w * cut.w;

    const double permanent =
        m.x * fabs(cut.x) +
        m.y * fabs(cut.y) +
        m.z * fabs(cut.z) +
        m.w * fabs(cut.w);

    return {det, permanent * Determinant4x4ErrorBound};
}

__host__ __device__ inline void twoSum(double a, double b, double& x, double& y) {
    x = a + b;
    const double bVirtual = x - a;
    const double aVirtual = x - bVirtual;
    const double bRoundoff = b - bVirtual;
    const double aRoundoff = a - aVirtual;
    y = aRoundoff + bRoundoff;
}

__host__ __device__ inline void twoProduct(double a, double b, double& x, double& y) {
    x = a * b;
    y = fma(a, b, -x);
}

__host__ __device__ inline int twoTwoDiff(double a1, double a0, double b1, double b0, double* res) {
    double _i, _j;
    double _0, _1, _2, _3;
    twoSum(a0, -b0, _i, _0);
    twoSum(a1, _i, _j, _1);
    twoSum(_j, -b1, _3, _2);
    res[0] = _0;
    res[1] = _1;
    res[2] = _2;
    res[3] = _3;
    return 4;
}

__host__ __device__ inline int scaleExpansion(int elen, const double* e, double b, double* h) {
    if (elen <= 0) return 0;
    double bProduct, bRoundoff;
    twoProduct(e[0], b, bProduct, bRoundoff);
    h[0] = bRoundoff;
    double Q = bProduct;
    for (int i = 1; i < elen; ++i) {
        double pHigh, pLow;
        twoProduct(e[i], b, pHigh, pLow);
        double sumHigh, sumLow;
        twoSum(Q, pLow, sumHigh, sumLow);
        h[2 * i - 1] = sumLow;
        twoSum(pHigh, sumHigh, Q, h[2 * i]);
    }
    h[2 * elen - 1] = Q;
    return 2 * elen;
}

__host__ __device__ inline int expansionSum(int elen, const double* e, int flen, const double* f, double* h) {
    if (elen == 0) {
        for (int i = 0; i < flen; ++i) h[i] = f[i];
        return flen;
    }
    if (flen == 0) {
        for (int i = 0; i < elen; ++i) h[i] = e[i];
        return elen;
    }

    int eindex = 0, findex = 0, hindex = 0;
    double Q, Qnew, hh;
    double enow = e[0], fnow = f[0];

    if ((fnow > enow) == (fnow > -enow)) {
        Q = enow;
        eindex = 1;
    } else {
        Q = fnow;
        findex = 1;
    }

    if (eindex < elen && findex < flen) {
        enow = e[eindex];
        fnow = f[findex];
        if ((fnow > enow) == (fnow > -enow)) {
            twoSum(enow, Q, Qnew, hh);
            eindex++;
        } else {
            twoSum(fnow, Q, Qnew, hh);
            findex++;
        }
        Q = Qnew;
        h[hindex++] = hh;
        while (eindex < elen && findex < flen) {
            enow = e[eindex];
            fnow = f[findex];
            if ((fnow > enow) == (fnow > -enow)) {
                twoSum(Q, enow, Qnew, hh);
                eindex++;
            } else {
                twoSum(Q, fnow, Qnew, hh);
                findex++;
            }
            Q = Qnew;
            h[hindex++] = hh;
        }
    }

    while (eindex < elen) {
        enow = e[eindex++];
        twoSum(Q, enow, Qnew, hh);
        Q = Qnew;
        h[hindex++] = hh;
    }

    while (findex < flen) {
        fnow = f[findex++];
        twoSum(Q, fnow, Qnew, hh);
        Q = Qnew;
        h[hindex++] = hh;
    }

    h[hindex++] = Q;
    return hindex;
}

__host__ __device__ inline int expansionSign(int hlen, const double* h) {
    for (int i = hlen - 1; i >= 0; --i) {
        if (h[i] > 0.0) return 1;
        if (h[i] < 0.0) return -1;
    }
    return 0;
}

__host__ __device__ inline int det3x3ExactExpansion(
    double3 p0, double3 p1, double3 p2, double* result) {
    auto compute2x2 = [](double ax, double ay, double bx, double by, double* res) {
        double v0, v1, v2, v3;
        twoProduct(ax, by, v0, v1);
        twoProduct(bx, ay, v2, v3);
        twoTwoDiff(v0, v1, v2, v3, res);
    };

    double m01[4], m02[4], m12[4];
    compute2x2(p1.y, p1.z, p2.y, p2.z, m01);
    compute2x2(p1.x, p1.z, p2.x, p2.z, m02);
    compute2x2(p1.x, p1.y, p2.x, p2.y, m12);

    double t0[8], t1[8], t2[8];
    const int l0 = scaleExpansion(4, m01, p0.x, t0);
    const int l1 = scaleExpansion(4, m02, -p0.y, t1);
    const int l2 = scaleExpansion(4, m12, p0.z, t2);

    double s0[16];
    const int ls0 = expansionSum(l0, t0, l1, t1, s0);
    return expansionSum(ls0, s0, l2, t2, result);
}

__host__ __device__ inline double expansionEstimate(int length, const double* expansion) {
    double estimate = 0.0;
    for (int i = 0; i < length; ++i) estimate += expansion[i];
    return estimate;
}

__host__ __device__ inline int det3x3ExactSign(double3 p0, double3 p1, double3 p2) {
    double expansion[32];
    const int length = det3x3ExactExpansion(p0, p1, p2, expansion);
    return expansionSign(length, expansion);
}

struct Dot3Result {
    int sign = 0;
    double value = 0.0;
    double errorBound = 0.0;
};

__device__ inline Dot3Result dot3FilteredExact(double3 a, double3 b) {
    const double p0 = a.x * b.x;
    const double p1 = a.y * b.y;
    const double p2 = a.z * b.z;
    const double value = p0 + p1 + p2;
    const double errorBound = (fabs(p0) + fabs(p1) + fabs(p2)) * 3.3306690738754716e-16;
    if (value > errorBound) return {1, value, errorBound};
    if (value < -errorBound) return {-1, value, errorBound};

    double e0[2], e1[2], e2[2];
    twoProduct(a.x, b.x, e0[1], e0[0]);
    twoProduct(a.y, b.y, e1[1], e1[0]);
    twoProduct(a.z, b.z, e2[1], e2[0]);
    double s0[4], s[8];
    const int l0 = expansionSum(2, e0, 2, e1, s0);
    const int l = expansionSum(l0, s0, 2, e2, s);
    return {expansionSign(l, s), value, errorBound};
}

struct PlaneEvalResult {
    int sign = 0;
    double value = 0.0;
    double errorBound = 0.0;
};

__host__ __device__ inline int planeEvaluateExactSign(double4 plane, double3 point) {
    double e0[2], e1[2], e2[2];
    twoProduct(plane.x, point.x, e0[1], e0[0]);
    twoProduct(plane.y, point.y, e1[1], e1[0]);
    twoProduct(plane.z, point.z, e2[1], e2[0]);
    double s0[4], s1[8], s2[16];
    const int l0 = expansionSum(2, e0, 2, e1, s0);
    const int l1 = expansionSum(l0, s0, 2, e2, s1);
    const double w[1] = {plane.w};
    const int l2 = expansionSum(l1, s1, 1, w, s2);
    return expansionSign(l2, s2);
}

__host__ __device__ inline PlaneEvalResult planeEvaluateFilteredExact(
    double4 plane, double3 point) {
    const double px = plane.x * point.x;
    const double py = plane.y * point.y;
    const double pz = plane.z * point.z;
    const double value = px + py + pz + plane.w;
    const double magnitude = fabs(px) + fabs(py) + fabs(pz) + fabs(plane.w);
    const double errorBound = magnitude * 3.3306690738754716e-16;
    if (value > errorBound) return {1, value, errorBound};
    if (value < -errorBound) return {-1, value, errorBound};
    return {planeEvaluateExactSign(plane, point), value, errorBound};
}

struct Orient2DResult {
    int sign = 0;
    double value = 0.0;
    double errorBound = 0.0;
};

__device__ inline Orient2DResult orient2dFilteredDouble(
    double2 a, double2 b, double2 c) {
    const double acx = a.x - c.x;
    const double acy = a.y - c.y;
    const double bcx = b.x - c.x;
    const double bcy = b.y - c.y;
    const double detleft = acx * bcy;
    const double detright = acy * bcx;
    const double det = detleft - detright;
    const double detsum = fabs(detleft) + fabs(detright);
    constexpr double errorFactor = 3.3306690738754716e-16;
    const double errorBound = errorFactor * detsum;
    if (det > errorBound) return {1, det, errorBound};
    if (det < -errorBound) return {-1, det, errorBound};
    double exactExpansion[32];
    const int exactLength = det3x3ExactExpansion(
        make_double3(a.x, a.y, 1.0),
        make_double3(b.x, b.y, 1.0),
        make_double3(c.x, c.y, 1.0),
        exactExpansion);
    return {
        expansionSign(exactLength, exactExpansion),
        expansionEstimate(exactLength, exactExpansion),
        errorBound};
}

__host__ __device__ inline int det4x4ExactSign(double4 p0, double4 p1, double4 p2, double4 p3) {
    auto compute2x2 = [](double ax, double ay, double bx, double by, double* res) {
        double v0, v1, v2, v3;
        twoProduct(ax, by, v0, v1);
        twoProduct(bx, ay, v2, v3);
        twoTwoDiff(v0, v1, v2, v3, res);
    };

    double m01[4], m02[4], m03[4], m12[4], m13[4], m23[4];
    compute2x2(p0.x, p0.y, p1.x, p1.y, m01);
    compute2x2(p0.x, p0.y, p2.x, p2.y, m02);
    compute2x2(p0.x, p0.y, p3.x, p3.y, m03);
    compute2x2(p1.x, p1.y, p2.x, p2.y, m12);
    compute2x2(p1.x, p1.y, p3.x, p3.y, m13);
    compute2x2(p2.x, p2.y, p3.x, p3.y, m23);

    auto compute3x3 = [](const double* a, double za, const double* b, double zb, const double* c, double zc, double* out, int& outLen) {
        double t0[8], t1[8], t2[8];
        const int l0 = scaleExpansion(4, a, za, t0);
        const int l1 = scaleExpansion(4, b, -zb, t1);
        const int l2 = scaleExpansion(4, c, zc, t2);
        double s0[16];
        const int ls0 = expansionSum(l0, t0, l1, t1, s0);
        outLen = expansionSum(ls0, s0, l2, t2, out);
    };

    double m012[24], m013[24], m023[24], m123[24];
    int l012 = 0, l013 = 0, l023 = 0, l123 = 0;
    compute3x3(m12, p0.z, m02, p1.z, m01, p2.z, m012, l012);
    compute3x3(m13, p0.z, m03, p1.z, m01, p3.z, m013, l013);
    compute3x3(m23, p0.z, m03, p2.z, m02, p3.z, m023, l023);
    compute3x3(m23, p1.z, m13, p2.z, m12, p3.z, m123, l123);

    double t0[48], t1[48], t2[48], t3[48];
    const int lt0 = scaleExpansion(l123, m123, p0.w, t0);
    const int lt1 = scaleExpansion(l023, m023, -p1.w, t1);
    const int lt2 = scaleExpansion(l013, m013, p2.w, t2);
    const int lt3 = scaleExpansion(l012, m012, -p3.w, t3);

    double s0[96], s1[96], sFinal[192];
    const int ls0 = expansionSum(lt0, t0, lt1, t1, s0);
    const int ls1 = expansionSum(lt2, t2, lt3, t3, s1);
    const int lFinal = expansionSum(ls0, s0, ls1, s1, sFinal);

    return -expansionSign(lFinal, sFinal);
}

} // namespace cudaRobust
