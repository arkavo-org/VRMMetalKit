//
// Copyright 2026 Arkavo
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

#include "SpringBoneTypes.h"

constant uint kRefChainSyntheticEnabled = 1u << 0;
constant uint kRefChainHasRingNeighbors = 1u << 1;
constant uint kRefChainForeignEnabled = 1u << 2;

constant uint kRefEnhancedEnabled = 1u << 0;
constant uint kRefEnhancedHasRestLimits = 1u << 1;

static inline float2 refSyntheticRadii(
    uint tailIdx,
    uint si,
    float colRadius,
    float syntheticHitRadius,
    bool ownBody,
    bool hasRestLimits,
    constant ReferenceEnhancedParams& enhancedParams,
    device const float2* syntheticRestLimits
) {
    float2 nominal = float2(colRadius + syntheticHitRadius, colRadius);
    if (ownBody && hasRestLimits) {
        float2 lim = syntheticRestLimits[tailIdx * enhancedParams.numSyntheticColliders + si];
        if (lim.x >= 0.0f) {
            return float2(min(nominal.x, lim.x), min(nominal.y, lim.y));
        }
    }
    return nominal;
}

// Own swept colliders form the prefix. Neighbors are discrete and may swap
// slots at each exchange. A cosmetic can admit either group independently.
static inline uint2 refProtectionRange(uint flags, constant ReferenceEnhancedParams& params) {
    uint boundary = params.numSyntheticColliders;
    uint start = (flags & kRefChainSyntheticEnabled) ? 0u : boundary;
    uint end = boundary + ((flags & kRefChainForeignEnabled) ? params.numForeignColliders : 0u);
    return uint2(start, end);
}

constant uint kRefAuxSegmentContact = 1u << 1;
constant uint kRefAuxHeadAttached = 1u << 2;

// Matches VRMSpringBoneBodyContactTrace.FallbackReason.
constant uint kRefUnreachableSurface = 1u;
constant uint kRefEnclosedLink = 2u;
constant uint kRefDegenerateGeometry = 3u;

static inline float4x4 refComposeTRS(float3 t, float4 q, float3 s) {
    float x = q.x;
    float y = q.y;
    float z = q.z;
    float w = q.w;
    float x2 = x + x;
    float y2 = y + y;
    float z2 = z + z;
    float xx = x * x2;
    float xy = x * y2;
    float xz = x * z2;
    float yy = y * y2;
    float yz = y * z2;
    float zz = z * z2;
    float wx = w * x2;
    float wy = w * y2;
    float wz = w * z2;

    float4 c0 = float4((1.0f - (yy + zz)) * s.x, (xy + wz) * s.x, (xz - wy) * s.x, 0.0f);
    float4 c1 = float4((xy - wz) * s.y, (1.0f - (xx + zz)) * s.y, (yz + wx) * s.y, 0.0f);
    float4 c2 = float4((xz + wy) * s.z, (yz - wx) * s.z, (1.0f - (xx + yy)) * s.z, 0.0f);
    float4 c3 = float4(t.x, t.y, t.z, 1.0f);
    return float4x4(c0, c1, c2, c3);
}

static inline float4x4 refInverseAffine(float4x4 m) {
    float3 c0 = m[0].xyz;
    float3 c1 = m[1].xyz;
    float3 c2 = m[2].xyz;
    float3 t  = m[3].xyz;

    float3 r0 = cross(c1, c2);
    float3 r1 = cross(c2, c0);
    float3 r2 = cross(c0, c1);
    float det = dot(c0, r0);
    if (abs(det) < 1e-12f) {
        return float4x4(1.0f);
    }
    float invDet = 1.0f / det;
    float3 invRow0 = r0 * invDet;
    float3 invRow1 = r1 * invDet;
    float3 invRow2 = r2 * invDet;

    float3 invC0 = float3(invRow0.x, invRow1.x, invRow2.x);
    float3 invC1 = float3(invRow0.y, invRow1.y, invRow2.y);
    float3 invC2 = float3(invRow0.z, invRow1.z, invRow2.z);
    float3 invT  = float3(-dot(invRow0, t), -dot(invRow1, t), -dot(invRow2, t));

    return float4x4(
        float4(invC0, 0.0f),
        float4(invC1, 0.0f),
        float4(invC2, 0.0f),
        float4(invT,  1.0f)
    );
}

// The projection sphere changes with live root scale and the solved parent.
static inline float refTravelAngle(float angle, float displacement, float radius) {
    if (displacement > 0.0f && radius > 1e-6f && displacement < 2.0f * radius) {
        float linearAngle = max(1.01e-4f, 2.0f * asin(displacement / (2.0f * radius)));
        return angle > 1e-4f ? min(angle, linearAngle) : linearAngle;
    }
    return angle;
}

// Matches VRMSpringBoneLimit.gpuType, where 3 is spherical.
constant uint kRefLimitCone = 1u;
constant uint kRefLimitHinge = 2u;

// Every angular bound on one bone for the current tick, in world space.
struct RefSwingLimit {
    float coneAngle;      // cone around the bone axis; <= 1e-4 means none
    uint type;            // VRMC_springBone_limit shape; 0 means none
    float2 angles;        // cone or hinge angle, or pitch and yaw
    float3x3 frame;       // limit axes in world space
    float3 travelAxis;    // direction from the head to the tail's rest target
    float2 travelCosSin;  // chain travel cone; x <= -1 means none
};

static inline bool refIsLimited(thread const RefSwingLimit& limit) {
    return limit.coneAngle > 1e-4f || limit.type != 0u || limit.travelCosSin.x > -1.0f;
}

static inline float3 refRotate(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

static inline RefSwingLimit refMakeSwingLimit(ReferenceJointDesc joint, float4x4 restWorld) {
    RefSwingLimit limit;
    limit.coneAngle = joint.angleLimit;
    limit.type = joint.limitType;
    limit.angles = joint.limitAngles;
    limit.frame = float3x3(1.0f);
    limit.travelAxis = float3(0.0f);
    limit.travelCosSin = float2(-1.0f, 0.0f);
    if (limit.type != 0u) {
        // Take the rotation out of a possibly scaled matrix, starting from the
        // bone so that uneven scale cannot bend the limit away from it.
        float3x3 toWorld = float3x3(restWorld[0].xyz, restWorld[1].xyz, restWorld[2].xyz);
        float3 b = joint.boneAxis;
        float3 t = normalize(cross(b, abs(b.x) < 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f)));
        float3 u = cross(b, t);
        float3 wb = toWorld * b;
        wb /= max(length(wb), 1e-12f);
        float3 wt = toWorld * t;
        wt -= wb * dot(wb, wt);
        wt /= max(length(wt), 1e-12f);
        float3 wu = cross(wb, wt);
        if (dot(wu, toWorld * u) < 0.0f) wu = -wu;
        float3x3 rotation = float3x3(wb, wt, wu) * transpose(float3x3(b, t, u));
        limit.frame = rotation * float3x3(refRotate(joint.limitRotation, float3(1.0f, 0.0f, 0.0f)),
                                          refRotate(joint.limitRotation, float3(0.0f, 1.0f, 0.0f)),
                                          refRotate(joint.limitRotation, float3(0.0f, 0.0f, 1.0f)));
    }
    return limit;
}

// Keep the tail within `cap` of its rest target. The tails that qualify form a
// cone on the bone sphere, so the cap needs no change in bone length.
static inline void refSetChainTravel(thread RefSwingLimit& limit, float3 toRestTail,
                                     float boneLength, float cap) {
    float d = length(toRestTail);
    if (d < 1e-6f || boneLength < 1e-6f) return;
    float gap = boneLength - d;
    float halfSinSq = (cap * cap - gap * gap) / (4.0f * boneLength * d);
    if (halfSinSq >= 1.0f) return;
    halfSinSq = max(halfSinSq, 0.0f);
    limit.travelAxis = toRestTail / d;
    limit.travelCosSin = float2(1.0f - 2.0f * halfSinSq,
                                2.0f * sqrt(halfSinSq * (1.0f - halfSinSq)));
}

static inline float3 refClampToCone(float3 dir, float3 axis, float cosLimit, float sinLimit) {
    float cosTheta = dot(dir, axis);
    float3 perp = dir - axis * cosTheta;
    float perpLen = length(perp);
    // Near the axis the cosine is too coarse to see a small swing. Use the sine there.
    if (cosLimit > 0.5f ? (cosTheta > 0.0f && perpLen <= sinLimit) : cosTheta >= cosLimit) return dir;
    return (perpLen > 1e-6f) ? axis * cosLimit + (perp / perpLen) * sinLimit : axis;
}

// VRMC_springBone_limit 1.0, including its singular directions. `v` is a unit
// direction in the limit's local space, where +Y is the reference direction.
static inline float3 refClampToShape(float3 v, uint type, float2 angles) {
    const float eps = 1e-12f;
    float c = cos(angles.x);
    float s = sin(angles.x);
    if (type == kRefLimitCone) {
        float across = v.x * v.x + v.z * v.z;
        if (c > 0.5f ? (v.y > 0.0f && across <= s * s) : v.y >= c) return v;
        if (across < eps) return float3(0.0f, c, s);
        float scale = s / sqrt(across);
        return float3(v.x * scale, c, v.z * scale);
    }
    float inPlane = v.y * v.y + v.z * v.z;
    if (type == kRefLimitHinge) {
        if (inPlane < eps) return float3(0.0f, 1.0f, 0.0f);
        v = float3(0.0f, v.yz / sqrt(inPlane));
        bool inside = c > 0.5f ? (v.y > 0.0f && abs(v.z) <= s) : v.y >= c;
        // Exactly backwards goes to +Z. Rotating into this space can leave a tiny -Z.
        bool negative = v.z < 0.0f && (v.y > 0.0f || v.z * v.z >= eps);
        return inside ? v : float3(0.0f, c, negative ? -s : s);
    }
    float pitch = 0.0f;
    if (v.y < 0.0f && v.x * v.x + v.z * v.z < eps) {
        pitch = M_PI_F;
    } else if (inPlane >= eps) {
        pitch = atan2(v.z, v.y);
    }
    float yaw = asin(clamp(v.x, -1.0f, 1.0f));
    if (abs(pitch) <= angles.x && abs(yaw) <= angles.y) return v;
    pitch = clamp(pitch, -angles.x, angles.x);
    yaw = clamp(yaw, -angles.y, angles.y);
    return float3(sin(yaw), cos(yaw) * cos(pitch), cos(yaw) * sin(pitch));
}

static inline float3 refApplyShapeLimit(float3 dir, thread const RefSwingLimit& limit) {
    if (limit.type == 0u) return dir;
    return limit.frame * refClampToShape(dir * limit.frame, limit.type, limit.angles);
}

static inline float3 refApplyConeLimit(float3 dir, float3 worldAxis, thread const RefSwingLimit& limit) {
    if (limit.coneAngle <= 1e-4f) return dir;
    // Take the sine directly: the cosine of a very small angle rounds to one.
    return refClampToCone(dir, worldAxis, cos(limit.coneAngle), abs(sin(limit.coneAngle)));
}

// Tests each bound on its own. Applied together, one can undo the other's change
// and make a direction outside the first look settled.
static inline bool refMeetsJointLimits(float3 dir, float3 worldAxis, thread const RefSwingLimit& limit) {
    return distance_squared(refApplyShapeLimit(dir, limit), dir) < 1e-6f
        && distance_squared(refApplyConeLimit(dir, worldAxis, limit), dir) < 1e-6f;
}

// Bounds can pull against each other, so repeat until they agree. A hinge can
// settle on the wrong side, which a second try from the middle of the last cone
// corrects. The chain travel cap runs last and holds when no direction fits.
static inline float3 refLimitDirection(float3 dir, float3 worldAxis, thread const RefSwingLimit& limit) {
    bool hasTravel = limit.travelCosSin.x > -1.0f;
    uint active = uint(limit.coneAngle > 1e-4f) + uint(limit.type != 0u) + uint(hasTravel);
    float3 result = dir;
    for (uint attempt = 0u; attempt < 2u; ++attempt) {
        float3 candidate = (attempt == 0u) ? dir : (hasTravel ? limit.travelAxis : worldAxis);
        for (uint pass = 0u; pass < 8u; ++pass) {
            float3 before = candidate;
            candidate = refApplyConeLimit(refApplyShapeLimit(candidate, limit), worldAxis, limit);
            if (hasTravel) {
                candidate = refClampToCone(candidate, limit.travelAxis, limit.travelCosSin.x, limit.travelCosSin.y);
            }
            if (active < 2u || distance_squared(candidate, before) < 1e-12f) break;
        }
        if (attempt == 0u) result = candidate;
        if (active < 2u) break;
        if (refMeetsJointLimits(candidate, worldAxis, limit)) {
            result = candidate;
            break;
        }
    }
    return result;
}

static inline float3 refProjectTail(float3 tail,
                                    float3 headPos,
                                    float boneLength,
                                    float3 worldAxis,
                                    thread const RefSwingLimit& limit) {
    float3 toTail = tail - headPos;
    float toLen = length(toTail);
    float3 dir = (toLen > 1e-7f) ? (toTail / toLen) : worldAxis;
    if (refIsLimited(limit)) {
        dir = refLimitDirection(dir, worldAxis, limit);
    }
    return headPos + dir * boneLength;
}

static inline void refEvaluateCollider(ReferenceCollider col,
                                       float3 tail,
                                       float hitRadius,
                                       thread float3& outDir,
                                       thread float& outDist) {
    const float eps = 1e-7f;
    if (col.shapeType == 0u) {
        // Outside sphere (VRMC_springBone-1.0)
        float3 delta = tail - col.p0;
        float len = length(delta);
        outDist = len - col.radius - hitRadius;
        outDir = (len > eps) ? (delta / len) : float3(0.0f);
    } else if (col.shapeType == 1u) {
        // Inside sphere (VRMC_springBone_extended_collider)
        float3 delta = col.p0 - tail;
        float len = length(delta);
        outDist = col.radius - hitRadius - len;
        outDir = (len > eps) ? (delta / len) : float3(0.0f);
    } else if (col.shapeType == 2u) {
        // Outside capsule (VRMC_springBone-1.0)
        float3 ab = col.p1 - col.p0;
        float abLenSq = dot(ab, ab);
        float3 delta = tail - col.p0;
        float d = dot(ab, delta);
        if (d <= 0.0f) {
            // Head hemisphere
        } else if (d >= abLenSq) {
            delta -= ab;
        } else {
            delta -= ab * (d / abLenSq);
        }
        float len = length(delta);
        outDist = len - col.radius - hitRadius;
        outDir = (len > eps) ? (delta / len) : float3(0.0f);
    } else if (col.shapeType == 3u) {
        // Inside capsule (VRMC_springBone_extended_collider)
        float3 ab = col.p1 - col.p0;
        float abLenSq = dot(ab, ab);
        float3 delta = tail - col.p0;
        float d = dot(ab, delta);
        if (d <= 0.0f) {
            // Head side
        } else if (d >= abLenSq) {
            delta -= ab;
        } else {
            delta -= ab * (d / abLenSq);
        }
        float3 inward = -delta;
        float len = length(inward);
        outDist = col.radius - hitRadius - len;
        outDir = (len > eps) ? (inward / len) : float3(0.0f);
    } else {
        // Plane (VRMC_springBone_extended_collider)
        outDist = dot(tail - col.p0, col.p1) - hitRadius;
        outDir = col.p1;
    }
}

// Intersect the length sphere with the allowed half-space. A normal
// push followed by radial projection can put an axial tail behind the plane.
static inline bool refResolvePlane(thread float3& tail, float3 head, float radius,
                                   float3 axis, float4 plane, float hitRadius) {
    float3 n = plane.xyz;
    float h = plane.w + hitRadius - dot(n, head);
    float3 v = tail - head;
    if (dot(v, n) >= h || radius <= 0.0f) return false;
    float3 tangent = v - n * dot(n, v);
    if (length_squared(tangent) < 1e-12f) {
        tangent = axis - n * dot(n, axis);
        if (length_squared(tangent) < 1e-12f) {
            tangent = cross(n, abs(n.x) < 0.9f ? float3(1, 0, 0) : float3(0, 0, 1));
        }
    }
    h = clamp(h, -radius, radius);
    tail = head + h * n + sqrt(max(0.0f, radius * radius - h * h)) * normalize(tangent);
    return true;
}

// MARK: - Enhanced Collision Geometry & Length-Preserving Solvers

struct RefSegmentClosest {
    float3 c1;
    float3 c2;
    float s;
    float t;
    float distSq;
};

static inline float refClosestParamOnSegment(float3 p, float3 a, float3 b) {
    float3 ab = b - a;
    float abLenSq = dot(ab, ab);
    return (abLenSq > 1e-12f) ? clamp(dot(p - a, ab) / abLenSq, 0.0f, 1.0f) : 0.0f;
}

static inline float3 refClosestPointOnSegment(float3 p, float3 a, float3 b) {
    float t = refClosestParamOnSegment(p, a, b);
    return a + (b - a) * t;
}

static inline RefSegmentClosest refSegmentSegmentClosest(float3 p1, float3 q1, float3 p2, float3 q2) {
    const float eps = 1e-9f;
    float3 d1 = q1 - p1;
    float3 d2 = q2 - p2;
    float3 r = p1 - p2;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    float f = dot(d2, r);
    float s = 0.0f;
    float t = 0.0f;
    if (a <= eps && e <= eps) {
        s = 0.0f;
        t = 0.0f;
    } else if (a <= eps) {
        s = 0.0f;
        t = clamp(f / e, 0.0f, 1.0f);
    } else {
        float c = dot(d1, r);
        if (e <= eps) {
            t = 0.0f;
            s = clamp(-c / a, 0.0f, 1.0f);
        } else {
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            s = (denom > eps) ? clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    float3 c1 = p1 + d1 * s;
    float3 c2 = p2 + d2 * t;
    float3 diff = c1 - c2;
    RefSegmentClosest out;
    out.c1 = c1;
    out.c2 = c2;
    out.s = s;
    out.t = t;
    out.distSq = dot(diff, diff);
    return out;
}

static inline float refRaySphereEntryDist(float3 ro, float3 rdn, float3 center, float r) {
    float3 oc = ro - center;
    float b = dot(rdn, oc);
    float c = dot(oc, oc) - r * r;
    float h = b * b - c;
    if (h < 0.0f) return -1.0f;
    return -b - sqrt(h);
}

static inline float refSweptCapsuleEntryDist(float3 ro, float3 rdn, float3 pa, float3 pb, float r) {
    float3 ba = pb - pa;
    float3 oa = ro - pa;
    float baba = dot(ba, ba);
    float bard = dot(ba, rdn);
    float baoa = dot(ba, oa);
    float rdoa = dot(rdn, oa);
    float oaoa = dot(oa, oa);
    float a = baba - bard * bard;
    if (a <= 1e-9f) {
        float s0 = refRaySphereEntryDist(ro, rdn, pa, r);
        float s1 = refRaySphereEntryDist(ro, rdn, pb, r);
        float best = -1.0f;
        if (s0 >= 0.0f) best = s0;
        if (s1 >= 0.0f && (best < 0.0f || s1 < best)) best = s1;
        return best;
    }
    float b = baba * rdoa - baoa * bard;
    float c = baba * oaoa - baoa * baoa - r * r * baba;
    float h = b * b - a * c;
    if (h >= 0.0f) {
        float s = (-b - sqrt(h)) / a;
        float y = baoa + s * bard;
        if (y > 0.0f && y < baba) return s;
        float3 oc = (y <= 0.0f) ? oa : (ro - pb);
        float cb = dot(rdn, oc);
        float cc = dot(oc, oc) - r * r;
        float ch = cb * cb - cc;
        if (ch > 0.0f) return -cb - sqrt(ch);
    }
    return -1.0f;
}

static inline float3 refOrthogonalUnit(float3 u, float3 hintA, float3 hintB, float3 hintC) {
    float3 v = hintA - u * dot(hintA, u);
    float vLen = length(v);
    if (vLen > 1e-6f) return v / vLen;

    v = hintB - u * dot(hintB, u);
    vLen = length(v);
    if (vLen > 1e-6f) return v / vLen;

    v = hintC - u * dot(hintC, u);
    vLen = length(v);
    if (vLen > 1e-6f) return v / vLen;

    float3 basis = (abs(u.x) < 0.9f) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    return normalize(cross(u, basis));
}

// Projects `target` onto the bone sphere S(headPos, boneLength) outside
// S(center, R), preserving exact bone length.
// Returns `currentTail` unchanged when S(headPos, boneLength) is already
// completely disjoint from S(center, R) (unreachable entry surface at length L).
static inline bool refProjectOutsideSphereOnBoneSphere(
    float3 currentTail,
    float3 target,
    float3 prevWorld,
    float3 headPos,
    float boneLength,
    float3 worldAxis,
    thread const RefSwingLimit& limit,
    float3 center,
    float R,
    float responseScale,
    thread float3& outResolved,
    thread ReferenceBodyContactTrace* contact = nullptr
) {
    if (boneLength <= 1e-6f || R <= 1e-6f) {
        if (contact) contact->fallbackReason = kRefDegenerateGeometry;
        outResolved = currentTail;
        return false;
    }

    float3 D = center - headPos;
    float d = length(D);

    // Entire bone sphere is outside the collider: no length-preserving point on
    // S(headPos, L) touches S(center, R).
    if (d >= boneLength + R - 1e-6f) {
        if (contact) contact->fallbackReason = kRefUnreachableSurface;
        outResolved = currentTail;
        return false;
    }

    float3 resolved;
    if (d + boneLength <= R + 1e-6f) {
        if (contact) contact->fallbackReason = kRefEnclosedLink;
        // Entire bone sphere sits inside the collider: point maximally away from center.
        float3 awayDir;
        if (d > 1e-6f) {
            awayDir = -D / d;
        } else {
            float3 fallback = target - center;
            float fbLen = length(fallback);
            awayDir = (fbLen > 1e-6f) ? (fallback / fbLen) : worldAxis;
        }
        resolved = headPos + awayDir * boneLength;
    } else if (d <= boneLength - R + 1e-6f) {
        // Collider sits strictly inside B(headPos, L): project target radially onto
        // S(headPos, L), tilting out of the tangent cone if headPos is outside R.
        float3 toTarget = target - headPos;
        float tLen = length(toTarget);
        float3 dir = (tLen > 1e-6f) ? (toTarget / tLen) : worldAxis;
        if (d > R + 1e-5f) {
            float3 u = D / d;
            float sinAlpha = clamp(R / d, 0.0f, 1.0f);
            float cosAlpha = sqrt(max(0.0f, 1.0f - sinAlpha * sinAlpha));
            if (dot(dir, u) > cosAlpha) {
                float3 perp = refOrthogonalUnit(u, dir, prevWorld - headPos, worldAxis);
                dir = u * cosAlpha + perp * sinAlpha;
            }
        }
        resolved = headPos + dir * boneLength;
    } else {
        // Exact circle intersection ∂S(headPos, L) ∩ ∂S(center, R).
        float3 u = D / d;
        float x = (d * d + boneLength * boneLength - R * R) / (2.0f * d);
        x = clamp(x, -boneLength, boneLength);
        float rCircle = sqrt(max(0.0f, boneLength * boneLength - x * x));
        float3 M = headPos + u * x;
        float3 w = refOrthogonalUnit(u, target - M, prevWorld - M, worldAxis);
        resolved = M + w * rCircle;
    }

    if (responseScale < 1.0f - 1e-5f) {
        resolved = mix(currentTail, resolved, clamp(responseScale, 0.0f, 1.0f));
        resolved = refProjectTail(resolved, headPos, boneLength, worldAxis, limit);
    } else if (refIsLimited(limit)) {
        resolved = refProjectTail(resolved, headPos, boneLength, worldAxis, limit);
    }

    outResolved = resolved;
    return true;
}

static inline bool refProjectInsideSphereOnBoneSphere(
    float3 currentTail,
    float3 headPos,
    float boneLength,
    float3 worldAxis,
    thread const RefSwingLimit& limit,
    float3 center,
    float innerR,
    thread float3& outResolved
) {
    float3 toTail = currentTail - center;
    float dist = length(toTail);
    if (innerR <= 1e-6f || dist <= innerR) {
        outResolved = currentTail;
        return false;
    }
    float3 D = center - headPos;
    float d = length(D);
    float3 resolved;
    if (d <= 1e-6f || d + boneLength <= innerR) {
        outResolved = currentTail;
        return false;
    } else if (d >= boneLength + innerR) {
        resolved = headPos + (D / d) * boneLength;
    } else if (boneLength >= d + innerR) {
        resolved = headPos + (D / d) * boneLength;
    } else {
        float3 u = D / d;
        float x = clamp((d * d + boneLength * boneLength - innerR * innerR) / (2.0f * d), -boneLength, boneLength);
        float rCircle = sqrt(max(0.0f, boneLength * boneLength - x * x));
        float3 M = headPos + u * x;
        float3 w = refOrthogonalUnit(u, currentTail - M, worldAxis, float3(0.0f, 1.0f, 0.0f));
        resolved = M + w * rCircle;
    }
    if (refIsLimited(limit)) {
        resolved = refProjectTail(resolved, headPos, boneLength, worldAxis, limit);
    }
    outResolved = resolved;
    return true;
}

static inline bool refResolveSyntheticSphere(
    thread float3& nextTail,
    float3 prevWorld,
    float3 headPos,
    float boneLength,
    float3 worldAxis,
    thread const RefSwingLimit& limit,
    float hitRadius,
    float effectiveR,
    float sweepCore,
    ReferenceSyntheticCollider col,
    bool hasPrevColliders,
    bool allowSweep,
    thread ReferenceBodyContactTrace* contact = nullptr
) {
    if (col.shapeType == 1u) {
        float innerR = max(0.0f, col.radius - hitRadius);
        float3 resolved;
        if (refProjectInsideSphereOnBoneSphere(nextTail, headPos, boneLength, worldAxis, limit,
                                               col.p0, innerR, resolved)) {
            nextTail = resolved;
            return true;
        }
        return false;
    }

    float R = effectiveR;
    float3 relPrev = hasPrevColliders ? (prevWorld + (col.p0 - col.prevP0)) : prevWorld;
    float3 toCenter = nextTail - col.p0;
    float dist = length(toCenter);

    if (dist < R) {
        float3 target = nextTail;
        if (allowSweep) {
            float3 seg = nextTail - relPrev;
            float3 m = relPrev - col.p0;
            float a = dot(seg, seg);
            float c = dot(m, m) - R * R;
            float mLen = length(m);
            bool outsideOrBoundaryInward = (c > 0.0f) || (mLen >= R - 1e-4f && dot(m, seg) < 0.0f);
            if (a > 1e-12f && outsideOrBoundaryInward) {
                float tClose = clamp(-dot(m, seg) / a, 0.0f, 1.0f);
                float distClose = length(m + tClose * seg);
                if (distClose < sweepCore) {
                    float t = -1.0f;
                    if (c <= 0.0f) {
                        t = 0.0f;
                    } else {
                        float b = 2.0f * dot(m, seg);
                        float disc = b * b - 4.0f * a * c;
                        if (disc >= 0.0f) {
                            t = (-b - sqrt(disc)) / (2.0f * a);
                        }
                    }
                    if (t >= 0.0f && t <= 1.0f) {
                        if (contact) contact->timeOfImpact = t;
                        float3 entry = relPrev + t * seg;
                        // Deep cross-center landing: redirect back to the entry hemisphere.
                        if (dot(toCenter, entry - col.p0) < 0.0f) {
                            target = entry;
                        }
                    }
                }
            }
        }
        float3 resolved;
        if (refProjectOutsideSphereOnBoneSphere(nextTail, target, relPrev, headPos, boneLength,
                                                worldAxis, limit, col.p0, R, col.responseScale,
                                                resolved, contact)) {
            nextTail = resolved;
            return true;
        }
        return false;
    }

    if (!allowSweep) return false;

    // Endpoint is outside: sweep relPrev -> nextTail with solid-core depth gate.
    float3 seg = nextTail - relPrev;
    float3 m = relPrev - col.p0;
    float a = dot(seg, seg);
    float c = dot(m, m) - R * R;
    float mLen = length(m);
    bool outsideOrBoundaryInward = (c > 0.0f) || (mLen >= R - 1e-4f && dot(m, seg) < 0.0f);
    if (a > 1e-12f && outsideOrBoundaryInward) {
        float tClose = clamp(-dot(m, seg) / a, 0.0f, 1.0f);
        float distClose = length(m + tClose * seg);
        if (distClose < sweepCore) {
            float t = -1.0f;
            if (c <= 0.0f) {
                t = 0.0f;
            } else {
                float b = 2.0f * dot(m, seg);
                float disc = b * b - 4.0f * a * c;
                if (disc >= 0.0f) {
                    t = (-b - sqrt(disc)) / (2.0f * a);
                }
            }
            if (t >= 0.0f && t <= 1.0f) {
                if (contact) contact->timeOfImpact = t;
                float3 entry = relPrev + t * seg;
                float3 resolved;
                if (refProjectOutsideSphereOnBoneSphere(nextTail, entry, relPrev, headPos, boneLength,
                                                        worldAxis, limit, col.p0, R, col.responseScale,
                                                        resolved, contact)) {
                    nextTail = resolved;
                    return true;
                }
            }
        }
    }
    return false;
}

static inline bool refProjectOutsideCapsuleOnBoneSphere(
    float3 currentTail,
    float3 target,
    float3 prevWorld,
    float3 headPos,
    float boneLength,
    float3 worldAxis,
    thread const RefSwingLimit& limit,
    float3 p0,
    float3 p1,
    float R,
    float responseScale,
    thread float3& outResolved,
    thread ReferenceBodyContactTrace* contact
) {
    float3 candidate = currentTail;
    float3 desired = target;
    bool moved = false;
    for (uint iter = 0u; iter < 2u; ++iter) {
        float3 axisPt = refClosestPointOnSegment((iter == 0u) ? desired : candidate, p0, p1);
        float3 resolved;
        if (!refProjectOutsideSphereOnBoneSphere(candidate, (iter == 0u) ? desired : candidate,
                                                 prevWorld, headPos, boneLength, worldAxis,
                                                 limit, axisPt, R, responseScale, resolved, contact)) {
            break;
        }
        candidate = resolved;
        moved = true;
        float3 checkAxis = refClosestPointOnSegment(candidate, p0, p1);
        if (length(candidate - checkAxis) >= R - 1e-5f) {
            break;
        }
    }
    outResolved = candidate;
    return moved;
}

// A strand can wedge between the shoulder cap and chest when the spring
// pulls into both. Slide along the circle shared by the cap and bone spheres
// toward the elbow, using at most the blocked motion and one stiffness step.
static inline float3 refSlideOffShoulder(
    float3 tail, float3 blocked, float3 head, float boneLength, float3 worldAxis,
    thread const RefSwingLimit& limit, ReferenceSyntheticCollider arm, float radius, float stiffnessStep
) {
    float3 shaft = arm.p1 - arm.p0;
    if (dot(blocked - arm.p0, shaft) > 0.0f || dot(tail - arm.p0, shaft) > 0.0f ||
        length_squared(shaft) < 1e-12f) return tail;

    float3 tangent = cross(tail - head, tail - arm.p0);
    if (length_squared(tangent) < 1e-12f) return tail;
    tangent = normalize(tangent);
    float step = min(stiffnessStep, distance(tail, blocked));
    float3 target = tail + tangent * (dot(tangent, normalize(shaft)) * step);
    float3 slid;
    if (refProjectOutsideSphereOnBoneSphere(tail, target, tail, head, boneLength,
                                            worldAxis, limit, arm.p0, radius, 1.0f, slid)
        && dot(slid - arm.p0, shaft) <= 0.0f) {
        return slid;
    }
    return tail;
}

static inline bool refResolveSyntheticCapsule(
    thread float3& nextTail,
    float3 prevWorld,
    float3 headPos,
    float boneLength,
    float3 worldAxis,
    thread const RefSwingLimit& limit,
    float hitRadius,
    float effectiveR,
    float sweepCore,
    ReferenceSyntheticCollider col,
    bool hasPrevColliders,
    bool allowSweep,
    float shoulderSlide = 0.0f,
    thread ReferenceBodyContactTrace* contact = nullptr
) {
    if (col.shapeType == 3u) {
        float innerR = max(0.0f, col.radius - hitRadius);
        float3 axisPt = refClosestPointOnSegment(nextTail, col.p0, col.p1);
        float3 resolved;
        if (refProjectInsideSphereOnBoneSphere(nextTail, headPos, boneLength, worldAxis, limit,
                                               axisPt, innerR, resolved)) {
            nextTail = resolved;
            return true;
        }
        return false;
    }

    float R = effectiveR;
    float3 relPrev = prevWorld;
    if (hasPrevColliders) {
        float uPrev = refClosestParamOnSegment(prevWorld, col.prevP0, col.prevP1);
        float3 prevAxisPt = mix(col.prevP0, col.prevP1, uPrev);
        float3 currAxisPt = mix(col.p0, col.p1, uPrev);
        relPrev = prevWorld + (currAxisPt - prevAxisPt);
    }

    float3 axisPt = refClosestPointOnSegment(nextTail, col.p0, col.p1);
    float3 toAxis = nextTail - axisPt;
    float dist = length(toAxis);

    if (dist < R) {
        float3 target = nextTail;
        if (allowSweep) {
            float3 prevAxis = refClosestPointOnSegment(relPrev, col.p0, col.p1);
            float3 prevFromAxis = relPrev - prevAxis;
            float prevDist = length(prevFromAxis);
            float3 seg = nextTail - relPrev;
            float segLen = length(seg);
            bool outsideOrBoundaryInward = (prevDist > R) || (prevDist >= R - 1e-4f && dot(prevFromAxis, seg) < 0.0f);
            if (segLen > 1e-6f && outsideOrBoundaryInward) {
                float axisApproach = sqrt(refSegmentSegmentClosest(relPrev, nextTail, col.p0, col.p1).distSq);
                if (axisApproach < sweepCore) {
                    float3 rdn = seg / segLen;
                    float sHit = (prevDist <= R) ? 0.0f : refSweptCapsuleEntryDist(relPrev, rdn, col.p0, col.p1, R);
                    if (sHit >= 0.0f && sHit <= segLen) {
                        if (contact) contact->timeOfImpact = sHit / segLen;
                        float3 entry = relPrev + rdn * sHit;
                        float3 entryAxis = refClosestPointOnSegment(entry, col.p0, col.p1);
                        if (dot(toAxis, entry - entryAxis) < 0.0f) {
                            target = entry;
                            shoulderSlide = 0.0f;
                        }
                    }
                }
            }
        }
        float3 resolved;
        if (refProjectOutsideCapsuleOnBoneSphere(nextTail, target, relPrev, headPos, boneLength,
                                                 worldAxis, limit, col.p0, col.p1, R,
                                                 col.responseScale, resolved, contact)) {
            if (shoulderSlide > 0.0f) {
                resolved = refSlideOffShoulder(resolved, nextTail, headPos, boneLength, worldAxis,
                                               limit, col, R, shoulderSlide);
            }
            nextTail = resolved;
            return true;
        }
        return false;
    }

    if (!allowSweep) return false;

    float3 seg = nextTail - relPrev;
    float segLen = length(seg);
    if (segLen > 1e-6f) {
        float3 prevAxis = refClosestPointOnSegment(relPrev, col.p0, col.p1);
        float3 prevFromAxis = relPrev - prevAxis;
        float prevDist = length(prevFromAxis);
        bool outsideOrBoundaryInward = (prevDist > R) || (prevDist >= R - 1e-4f && dot(prevFromAxis, seg) < 0.0f);
        if (outsideOrBoundaryInward) {
            float axisApproach = sqrt(refSegmentSegmentClosest(relPrev, nextTail, col.p0, col.p1).distSq);
            if (axisApproach < sweepCore) {
                float3 rdn = seg / segLen;
                float sHit = (prevDist <= R) ? 0.0f : refSweptCapsuleEntryDist(relPrev, rdn, col.p0, col.p1, R);
                if (sHit >= 0.0f && sHit <= segLen) {
                    if (contact) contact->timeOfImpact = sHit / segLen;
                    float3 entry = relPrev + rdn * sHit;
                    float3 resolved;
                    if (refProjectOutsideCapsuleOnBoneSphere(nextTail, entry, relPrev, headPos, boneLength,
                                                             worldAxis, limit, col.p0, col.p1, R,
                                                             col.responseScale, resolved, contact)) {
                        nextTail = resolved;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Length-preserving tangent-cone resolution for bone segment [headPos, nextTail]
// against outside sphere (a == b) or capsule [a, b] of inflated radius R.
static inline bool refResolveSegmentSpanLengthPreserving(
    thread float3& nextTail,
    float3 headPos,
    float boneLength,
    float3 worldAxis,
    thread const RefSwingLimit& limit,
    float3 a,
    float3 b,
    float R,
    float responseScale
) {
    if (boneLength <= 1e-6f || R <= 1e-6f) return false;
    RefSegmentClosest cp = refSegmentSegmentClosest(headPos, nextTail, a, b);
    if (cp.distSq >= R * R || cp.s <= 0.0f || cp.s >= 1.0f) return false;

    float3 Q = cp.c2;
    float3 D = Q - headPos;
    float d = length(D);
    float3 resolved;

    if (d > R + 1e-5f) {
        float3 u = D / d;
        float sinAlpha = clamp(R / d, 0.0f, 1.0f);
        float cosAlpha = sqrt(max(0.0f, 1.0f - sinAlpha * sinAlpha));
        float3 dir = normalize(nextTail - headPos);
        if (dot(dir, u) <= cosAlpha) return false;
        float3 outwardHint = (cp.distSq > 1e-10f) ? (cp.c1 - cp.c2) : (nextTail - Q);
        float3 perp = refOrthogonalUnit(u, outwardHint, dir, worldAxis);
        float3 newDir = u * cosAlpha + perp * sinAlpha;
        resolved = headPos + newDir * boneLength;
    } else {
        float dist = sqrt(cp.distSq);
        float3 normal = (dist > 1e-5f)
            ? ((cp.c1 - cp.c2) / dist)
            : refOrthogonalUnit(normalize(nextTail - headPos), worldAxis, float3(0.0f, 1.0f, 0.0f), float3(1.0f, 0.0f, 0.0f));
        resolved = refProjectTail(nextTail + normal * (R - dist), headPos, boneLength, worldAxis, limit);
    }

    if (responseScale < 1.0f - 1e-5f) {
        resolved = refProjectTail(mix(nextTail, resolved, clamp(responseScale, 0.0f, 1.0f)),
                                  headPos, boneLength, worldAxis, limit);
    } else if (refIsLimited(limit)) {
        resolved = refProjectTail(resolved, headPos, boneLength, worldAxis, limit);
    }

    nextTail = resolved;
    return true;
}

static inline void refApplyCenterVelocityCorrection(
    thread float3& prevCenter,
    float3 newCurrCenter,
    float3 unadjustedCenter
) {
    float3 corr = newCurrCenter - unadjustedCenter;
    float corrLen = length(corr);
    if (corrLen <= 1e-7f) return;
    float3 n = corr / corrLen;
    prevCenter += corr;
    float vn = dot(newCurrCenter - prevCenter, n);
    if (vn < 0.0f) {
        prevCenter += n * vn;
    }
}

static inline bool refResolveRingChordAgainstCapsule(
    thread float3& tailPos,
    float3 prevWorld,
    float3 nbPos,
    ReferenceSyntheticCollider col,
    float effectiveR
) {
    float R = effectiveR;
    RefSegmentClosest cp = refSegmentSegmentClosest(tailPos, nbPos, col.p0, col.p1);
    if (cp.distSq >= R * R) return false;

    float oneMinusS = 1.0f - cp.s;
    float denom = oneMinusS * oneMinusS + cp.s * cp.s;
    float weight = clamp(oneMinusS / max(denom, 1e-6f), 0.0f, 1.0f);
    if (weight <= 1e-4f) return false;

    float dist = sqrt(cp.distSq);
    float penetration = R - dist;
    float3 outward;
    if (dist > 1e-5f) {
        outward = (cp.c1 - cp.c2) / dist;
    } else {
        float3 fb = prevWorld - cp.c2;
        float fbLen = length(fb);
        outward = (fbLen > 1e-5f) ? (fb / fbLen) : float3(0.0f, 0.0f, 1.0f);
    }
    tailPos += outward * (penetration * weight * col.responseScale);
    return true;
}

// MARK: - Pass 1: Per-Chain Reference Verlet + Enhanced Collision Kernel

// Per-chain VRMC_springBone 1.0 reference Verlet integration kernel.
// Chains are ordered by hierarchy dependency level and dispatched one level
// at a time (`levelSlice = (startIndex, count)`). Each thread advances one
// chain strictly from root to tip and records every joint's updated world
// matrix into `jointWorldMatrices` so any nested child chain in a later level
// observes its parent chain's same-frame pose.
kernel void springBoneReferenceStep(
    device float3* bonePosPrev [[buffer(0)]],
    device float3* bonePosCurr [[buffer(1)]],
    device float3* refPrevTail [[buffer(2)]],
    device float3* refCurrTail [[buffer(3)]],
    device float4* outRotations [[buffer(4)]],
    constant ReferenceStepParams& params [[buffer(5)]],
    constant ReferenceChainDesc* chains [[buffer(6)]],
    constant ReferenceJointDesc* joints [[buffer(7)]],
    constant uint* chainColliderIndices [[buffer(8)]],
    constant ReferenceCollider* colliders [[buffer(9)]],
    device ReferenceSegmentTraceHeader* traceHeaders [[buffer(10)]],
    device float3* traceTails [[buffer(11)]],
    device float4x4* jointWorldMatrices [[buffer(12)]],
    constant uint2& levelSlice [[buffer(13)]],
    device float3* outTailSnapshot [[buffer(14)]],
    constant ReferenceEnhancedParams& enhancedParams [[buffer(15)]],
    constant ReferenceSyntheticCollider* syntheticColliders [[buffer(16)]],
    constant SpringBoneCollisionAux* collisionAux [[buffer(17)]],
    device float3* preChordWorldPos [[buffer(18)]],
    device float4* settledRotations [[buffer(19)]],
    constant float4& floorPlane [[buffer(20)]],
    device ReferenceBodyContactTrace* traceContacts [[buffer(21)]],
    device const float2* syntheticRestLimits [[buffer(22)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= levelSlice.y) return;
    uint chainIdx = levelSlice.x + tid;
    if (chainIdx >= params.numChains) return;
    if (params.deltaTime <= 0.0f) return;

    ReferenceChainDesc chain = chains[chainIdx];
    float4x4 parentWorldMatrix = (chain.parentDepBoneIndex != 0xFFFFFFFFu)
        ? (jointWorldMatrices[chain.parentDepBoneIndex] * chain.parentDepRelativePrefix)
        : chain.rootParentWorld;

    // The readback slot rotates even for a frozen chain. Copy the live pose
    // without advancing Verlet history or testing any contacts.
    if (chain.asleep != 0u) {
        for (uint i = chain.boneStart; i < chain.boneStart + chain.boneCount; ++i) {
            if (chain.hasDependents != 0u) {
                // A child can be awake in a different readback slot from the
                // one where its parent settled. Publish the frozen hierarchy.
                ReferenceJointDesc joint = joints[i];
                bool root = i == chain.boneStart;
                float4x4 local = refComposeTRS(root ? chain.rootLiveTranslation : joint.initialTranslation,
                                               settledRotations[i],
                                               root ? chain.rootLiveScale : joint.initialScale);
                float4x4 world = parentWorldMatrix * local;
                jointWorldMatrices[i] = world;
                parentWorldMatrix = world * joint.childRelativePrefix;
            }
            outRotations[i] = settledRotations[i];
            outTailSnapshot[i] = refPrevTail[i];
            outTailSnapshot[params.numBones + i] = refCurrTail[i];
            outTailSnapshot[2u * params.numBones + i] = bonePosCurr[i];
            outTailSnapshot[3u * params.numBones + i] = bonePosCurr[i];
        }
        return;
    }

    if (chain.boneCount < 2u) {
        if (chain.boneCount == 1u) {
            ReferenceJointDesc rootJoint = joints[chain.boneStart];
            float4x4 localInit = refComposeTRS(chain.rootLiveTranslation,
                                               rootJoint.initialLocalRotation,
                                               chain.rootLiveScale);
            float4x4 rootWorld = parentWorldMatrix * localInit;
            float3 rootPos = rootWorld[3].xyz;
            float3 prevRootPos = bonePosCurr[chain.boneStart];
            bonePosPrev[chain.boneStart] = prevRootPos;
            bonePosCurr[chain.boneStart] = rootPos;
            preChordWorldPos[chain.boneStart] = rootPos;
            jointWorldMatrices[chain.boneStart] = rootWorld;
            settledRotations[chain.boneStart] = outRotations[chain.boneStart] = rootJoint.initialLocalRotation;
            outTailSnapshot[chain.boneStart] = refPrevTail[chain.boneStart];
            outTailSnapshot[params.numBones + chain.boneStart] = refCurrTail[chain.boneStart];
            outTailSnapshot[2u * params.numBones + chain.boneStart] = prevRootPos;
            outTailSnapshot[3u * params.numBones + chain.boneStart] = rootPos;
        }
        return;
    }

    bool enhancedEnabled = (enhancedParams.enabled & kRefEnhancedEnabled) != 0u;
    bool hasRestLimits = (enhancedParams.enabled & kRefEnhancedHasRestLimits) != 0u;
    uint2 protection = refProtectionRange(chain.enhancedFlags, enhancedParams);

    // Unswung chain and its length so far, tracked only for a chain travel cap.
    bool capsTravel = joints[chain.boneStart].tipTravelFraction > 0.0f;
    float4x4 restParent = parentWorldMatrix;
    float restArc = 0.0f;

    for (uint j = 0u; j + 1u < chain.boneCount; ++j) {
        uint headIdx = chain.boneStart + j;
        uint tailIdx = headIdx + 1u;
        ReferenceJointDesc joint = joints[headIdx];

        float3 headT = (j == 0u) ? chain.rootLiveTranslation : joint.initialTranslation;
        float3 headS = (j == 0u) ? chain.rootLiveScale : joint.initialScale;
        float4x4 localInit = (j == 0u)
            ? refComposeTRS(headT, joint.initialLocalRotation, headS)
            : joint.initialLocalMatrix;

        float4x4 worldSpaceInitialMatrix = parentWorldMatrix * localInit;
        float3 headWorldPos = worldSpaceInitialMatrix[3].xyz;

        if (j == 0u) {
            float3 prevHeadPos = bonePosCurr[headIdx];
            bonePosPrev[headIdx] = prevHeadPos;
            bonePosCurr[headIdx] = headWorldPos;
            preChordWorldPos[headIdx] = headWorldPos;
            outTailSnapshot[headIdx] = refPrevTail[headIdx];
            outTailSnapshot[params.numBones + headIdx] = refCurrTail[headIdx];
            outTailSnapshot[2u * params.numBones + headIdx] = prevHeadPos;
            outTailSnapshot[3u * params.numBones + headIdx] = headWorldPos;
        }

        float3 restChildWorldPos = (worldSpaceInitialMatrix * float4(joint.initialLocalChildPos, 1.0f)).xyz;
        float boneLength = length(restChildWorldPos - headWorldPos);
        joint.angleLimit = refTravelAngle(joint.angleLimit, joint.maxDisplacement, boneLength);
        RefSwingLimit limit = refMakeSwingLimit(joint, worldSpaceInitialMatrix);
        if (capsTravel) {
            float4x4 restWorld = restParent * localInit;
            float3 restTail = (restWorld * float4(joint.initialLocalChildPos, 1.0f)).xyz;
            restArc += distance(restTail, restWorld[3].xyz);
            refSetChainTravel(limit, restTail - headWorldPos, boneLength, joint.tipTravelFraction * restArc);
            restParent = restWorld * joint.childRelativePrefix;
        }

        float3 rawAxis = (worldSpaceInitialMatrix * float4(joint.boneAxis, 0.0f)).xyz;
        float rawAxisLen = length(rawAxis);
        float3 worldSpaceBoneAxis = (rawAxisLen > 1e-7f)
            ? (rawAxis / rawAxisLen)
            : float3(0.0f, -1.0f, 0.0f);

        // 1. Center-space Verlet inertia, then convert to world space and add
        //    world-space stiffness and gravity/external forces.
        float3 currTailCenter = refCurrTail[tailIdx];
        float3 prevTailCenter = refPrevTail[tailIdx];
        float drag = saturate(joint.dragForce * params.dragMultiplier);
        float3 nextTailCenter = currTailCenter + (currTailCenter - prevTailCenter) * (1.0f - drag);
        float3 nextTail = (chain.centerToWorld * float4(nextTailCenter, 1.0f)).xyz;
        nextTail += worldSpaceBoneAxis * (joint.stiffness * params.deltaTime);
        nextTail += (joint.gravityDir * joint.gravityPower + params.externalForce) * params.deltaTime;

        nextTail += (chain.windScale * (params.wind + chain.airflow) + chain.inertia) * params.deltaTime;

        // 2. Length projection before collision.
        nextTail = refProjectTail(nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit);

        if (params.traceEnabled != 0u) {
            ReferenceSegmentTraceHeader hdr;
            hdr.headPosition = headWorldPos;
            hdr.boneLength = boneLength;
            hdr.colliderCount = chain.colliderCount;
            hdr.tailOffset = joint.traceTailOffset;
            hdr.contactCount = 0u;
            traceHeaders[joint.traceHeaderIndex] = hdr;
            traceTails[joint.traceTailOffset] = nextTail;
        }

        // 3. Per-collider push + length projection after each colliding authored collider.
        float4 residualPlane = float4(0.0f);
        for (uint ci = 0u; ci < chain.colliderCount; ++ci) {
            uint colIdx = chainColliderIndices[chain.colliderStart + ci];
            ReferenceCollider col = colliders[colIdx];
            float3 dir;
            float dist;
            refEvaluateCollider(col, nextTail, joint.hitRadius, dir, dist);
            if (dist < 0.0f) {
                if (enhancedEnabled && col.shapeType == 4u) {
                    residualPlane = float4(dir, dot(dir, col.p0));
                }
                nextTail = nextTail - dir * dist;
                nextTail = refProjectTail(nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit);
            }
            if (params.traceEnabled != 0u) {
                traceTails[joint.traceTailOffset + 1u + ci] = nextTail;
            }
        }

        float3 prevTailWorld = bonePosCurr[tailIdx];
        float3 tailAfterAuthored = nextTail;
        bool enhancedTriggered = false;

        // 4. VMK Enhanced Collision Protection (strictly after authored colliders).
        //    When no enhanced collider or segment guard fires, `nextTail` and
        //    center-space velocity history remain bit-identical to standard reference.
        if (enhancedEnabled) {
            if (any(residualPlane.xyz != 0.0f)) {
                enhancedTriggered = refResolvePlane(nextTail, headWorldPos, boneLength,
                                                    worldSpaceBoneAxis, residualPlane, joint.hitRadius);
                if (enhancedTriggered && refIsLimited(limit)) {
                    nextTail = refProjectTail(nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit);
                }
            }
            if ((chain.enhancedFlags & kRefChainForeignEnabled) && any(floorPlane.xyz != 0.0f)) {
                if (refResolvePlane(nextTail, headWorldPos, boneLength,
                                    worldSpaceBoneAxis, floorPlane, joint.hitRadius)) {
                    enhancedTriggered = true;
                    if (refIsLimited(limit)) {
                        nextTail = refProjectTail(nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit);
                    }
                }
            }
            bool hasPrevCols = (enhancedParams.hasPrevColliders != 0u);
            float3 prevForSweep = hasPrevCols
                ? prevTailWorld
                : (chain.centerToWorld * float4(currTailCenter, 1.0f)).xyz;
            SpringBoneCollisionAux aux = collisionAux[tailIdx];
            float syntheticHitRadius = max(joint.hitRadius, aux.syntheticRadius);
            bool hasSegmentContact = (aux.flags & kRefAuxSegmentContact) != 0u;

            if (protection.x < protection.y) {
                uint contactCount = 0u;
                for (uint si = protection.x; si < protection.y; ++si) {
                    ReferenceSyntheticCollider col = syntheticColliders[si];
                    bool ownBody = si < enhancedParams.numSyntheticColliders;
                    float2 radii = refSyntheticRadii(
                        tailIdx, si, col.radius, syntheticHitRadius,
                        ownBody, hasRestLimits, enhancedParams, syntheticRestLimits);
                    bool record = params.traceEnabled && ownBody && (col.shapeType == 0u || col.shapeType == 2u);
                    ReferenceBodyContactTrace contact = {si, -1.0f, 0.0f, radii.x, 0u};
                    float3 before = nextTail;
                    bool didHit = false;
                    bool headAgainstArm = false;
                    if (col.shapeType <= 1u) {
                        didHit = refResolveSyntheticSphere(
                            nextTail, prevForSweep, headWorldPos, boneLength,
                            worldSpaceBoneAxis, limit, syntheticHitRadius,
                            radii.x, radii.y, col, hasPrevCols, ownBody,
                            record ? &contact : nullptr);
                    } else {
                        headAgainstArm = (aux.flags & kRefAuxHeadAttached) != 0u &&
                            ownBody && col.shapeType == 2u && col.isUpperArm != 0u;
                        // Only an interior joint can hold the rest of a strand
                        // across the shoulder. A free tip keeps its normal response.
                        bool canSlide = headAgainstArm && j + 2u < chain.boneCount;
                        didHit = refResolveSyntheticCapsule(
                            nextTail, prevForSweep, headWorldPos, boneLength,
                            worldSpaceBoneAxis, limit, syntheticHitRadius,
                            radii.x, radii.y, col, hasPrevCols, ownBody,
                            canSlide ? joint.stiffness * params.deltaTime : 0.0f,
                            record ? &contact : nullptr);
                    }
                    // Two clear endpoints can straddle the arm. Only the bare
                    // capsule blocks the span here, leaving shallow grazes free.
                    if (headAgainstArm && !hasSegmentContact) {
                        bool spanHit = refResolveSegmentSpanLengthPreserving(
                            nextTail, headWorldPos, boneLength, worldSpaceBoneAxis,
                            limit, col.p0, col.p1, radii.y, col.responseScale);
                        if (spanHit && !didHit) {
                            contact.inflatedRadius = radii.y;
                        }
                        didHit |= spanHit;
                    }
                    if (record && (didHit || contact.fallbackReason != 0u)) {
                        contact.correctionDistance = distance(nextTail, before);
                        uint base = joint.traceHeaderIndex * enhancedParams.numSyntheticColliders;
                        traceContacts[base + contactCount++] = contact;
                    }
                    if (didHit) {
                        enhancedTriggered = true;
                    }
                }

                if (params.traceEnabled) traceHeaders[joint.traceHeaderIndex].contactCount = contactCount;

                // Local discrete refinement when multiple overlapping colliders touch the same bone.
                if (enhancedTriggered && protection.y - protection.x > 1u) {
                    for (uint refine = 0u; refine < 2u; ++refine) {
                        bool anyAdjusted = false;
                        for (uint si = protection.x; si < protection.y; ++si) {
                            ReferenceSyntheticCollider col = syntheticColliders[si];
                            bool ownBody = si < enhancedParams.numSyntheticColliders;
                            float2 radii = refSyntheticRadii(
                                tailIdx, si, col.radius, syntheticHitRadius,
                                ownBody, hasRestLimits, enhancedParams, syntheticRestLimits);
                            bool didHit = false;
                            if (col.shapeType <= 1u) {
                                didHit = refResolveSyntheticSphere(
                                    nextTail, prevForSweep, headWorldPos, boneLength,
                                    worldSpaceBoneAxis, limit, syntheticHitRadius,
                                    radii.x, radii.y, col, hasPrevCols, false);
                            } else {
                                didHit = refResolveSyntheticCapsule(
                                    nextTail, prevForSweep, headWorldPos, boneLength,
                                    worldSpaceBoneAxis, limit, syntheticHitRadius,
                                    radii.x, radii.y, col, hasPrevCols, false);
                            }
                            if (didHit) anyAdjusted = true;
                        }
                        if (!anyAdjusted) break;
                    }
                }
            }

            // Garment spring-segment span protection (length-preserving tangent cone).
            if (hasSegmentContact) {
                bool segAdjusted = false;
                for (uint ci = 0u; ci < chain.colliderCount; ++ci) {
                    uint colIdx = chainColliderIndices[chain.colliderStart + ci];
                    ReferenceCollider col = colliders[colIdx];
                    if (col.shapeType == 0u) {
                        if (refResolveSegmentSpanLengthPreserving(
                            nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit,
                            col.p0, col.p0, col.radius + joint.hitRadius, 1.0f)) {
                            segAdjusted = true;
                        }
                    } else if (col.shapeType == 2u) {
                        if (refResolveSegmentSpanLengthPreserving(
                            nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit,
                            col.p0, col.p1, col.radius + joint.hitRadius, 1.0f)) {
                            segAdjusted = true;
                        }
                    }
                }
                if (protection.x < protection.y) {
                    for (uint si = protection.x; si < protection.y; ++si) {
                        ReferenceSyntheticCollider col = syntheticColliders[si];
                        bool ownBody = si < enhancedParams.numSyntheticColliders;
                        float2 radii = refSyntheticRadii(
                            tailIdx, si, col.radius, syntheticHitRadius,
                            ownBody, hasRestLimits, enhancedParams, syntheticRestLimits);
                        if (col.shapeType == 0u) {
                            if (refResolveSegmentSpanLengthPreserving(
                                nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit,
                                col.p0, col.p0, radii.x, col.responseScale)) {
                                segAdjusted = true;
                            }
                        } else if (col.shapeType == 2u) {
                            if (refResolveSegmentSpanLengthPreserving(
                                nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit,
                                col.p0, col.p1, radii.x, col.responseScale)) {
                                segAdjusted = true;
                            }
                        }
                    }
                }
                if (segAdjusted) {
                    enhancedTriggered = true;
                    if (protection.x < protection.y) {
                        for (uint si = protection.x; si < protection.y; ++si) {
                            ReferenceSyntheticCollider col = syntheticColliders[si];
                            bool ownBody = si < enhancedParams.numSyntheticColliders;
                            float2 radii = refSyntheticRadii(
                                tailIdx, si, col.radius, syntheticHitRadius,
                                ownBody, hasRestLimits, enhancedParams, syntheticRestLimits);
                            if (col.shapeType <= 1u) {
                                refResolveSyntheticSphere(
                                    nextTail, prevForSweep, headWorldPos, boneLength,
                                    worldSpaceBoneAxis, limit, syntheticHitRadius,
                                    radii.x, radii.y, col, hasPrevCols, false);
                            } else {
                                refResolveSyntheticCapsule(
                                    nextTail, prevForSweep, headWorldPos, boneLength,
                                    worldSpaceBoneAxis, limit, syntheticHitRadius,
                                    radii.x, radii.y, col, hasPrevCols, false);
                            }
                        }
                    }
                }
            }
        }

        // Final travel-limit and length projection after all authored and enhanced colliders.
        if (refIsLimited(limit)) {
            nextTail = refProjectTail(nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit);
        }

        // 5. Persist center-space tail state (with gated contact velocity correction),
        //    per-frame readback snapshot, and world-space positions.
        float3 newCurrTailCenter = (chain.worldToCenter * float4(nextTail, 1.0f)).xyz;
        float3 newPrevTailCenter = currTailCenter;
        if (enhancedTriggered && length(nextTail - tailAfterAuthored) > 1e-7f) {
            float3 tailAfterAuthoredCenter = (chain.worldToCenter * float4(tailAfterAuthored, 1.0f)).xyz;
            refApplyCenterVelocityCorrection(newPrevTailCenter, newCurrTailCenter, tailAfterAuthoredCenter);
        }

        refPrevTail[tailIdx] = newPrevTailCenter;
        refCurrTail[tailIdx] = newCurrTailCenter;
        bonePosPrev[tailIdx] = prevTailWorld;
        bonePosCurr[tailIdx] = nextTail;
        preChordWorldPos[tailIdx] = nextTail;
        outTailSnapshot[tailIdx] = newPrevTailCenter;
        outTailSnapshot[params.numBones + tailIdx] = newCurrTailCenter;
        outTailSnapshot[2u * params.numBones + tailIdx] = prevTailWorld;
        outTailSnapshot[3u * params.numBones + tailIdx] = nextTail;

        // 6. Compute exact head rotation (no deadzone) and propagate parentWorldMatrix.
        float4x4 worldSpaceInitialMatrixInv = refInverseAffine(worldSpaceInitialMatrix);
        float3 localNextTail = (worldSpaceInitialMatrixInv * float4(nextTail, 1.0f)).xyz;
        float localLen = length(localNextTail);
        float4 newRot = joint.initialLocalRotation;
        if (localLen > 1e-7f) {
            float4 swing = springQuatFromTo(joint.boneAxis, localNextTail / localLen);
            newRot = normalize(springQuatMul(joint.initialLocalRotation, swing));
        }
        settledRotations[headIdx] = outRotations[headIdx] = newRot;

        float4x4 headLocalMatrix = refComposeTRS(headT, newRot, headS);
        float4x4 headWorldMatrix = parentWorldMatrix * headLocalMatrix;
        jointWorldMatrices[headIdx] = headWorldMatrix;
        parentWorldMatrix = headWorldMatrix * joint.childRelativePrefix;
    }

    // Record the terminal tail node's updated world matrix and initial rotation so a nested chain
    // rooted at or below the terminal tail joint also sees the same-frame pose.
    uint lastIdx = chain.boneStart + chain.boneCount - 1u;
    jointWorldMatrices[lastIdx] = parentWorldMatrix * joints[lastIdx].initialLocalMatrix;
    settledRotations[lastIdx] = outRotations[lastIdx] = joints[lastIdx].initialLocalRotation;
}

// MARK: - Pass 2: Race-Free Skirt Ring-Span Chord Resolution

// Dispatched after Pass 1 only when enhanced collision is active and at least one
// chain in `levelSlice` participates in a cloth ring sheet (`SpringBoneSkirtRingDetector`).
// Reads immutable post-Pass-1 world positions from `preChordWorldPos` so neighbor
// lookups never race across SIMD groups, then projects any chord-displaced joint
// length-preservingly back onto its bone sphere and updates rotations/state.
kernel void springBoneReferenceRingChords(
    device float3* bonePosPrev [[buffer(0)]],
    device float3* bonePosCurr [[buffer(1)]],
    device float3* refPrevTail [[buffer(2)]],
    device float3* refCurrTail [[buffer(3)]],
    device float4* outRotations [[buffer(4)]],
    constant ReferenceStepParams& params [[buffer(5)]],
    constant ReferenceChainDesc* chains [[buffer(6)]],
    constant ReferenceJointDesc* joints [[buffer(7)]],
    device float4x4* jointWorldMatrices [[buffer(12)]],
    constant uint2& levelSlice [[buffer(13)]],
    device float3* outTailSnapshot [[buffer(14)]],
    constant ReferenceEnhancedParams& enhancedParams [[buffer(15)]],
    constant ReferenceSyntheticCollider* syntheticColliders [[buffer(16)]],
    constant SpringBoneCollisionAux* collisionAux [[buffer(17)]],
    device const float3* preChordWorldPos [[buffer(18)]],
    device float4* settledRotations [[buffer(19)]],
    device const float2* syntheticRestLimits [[buffer(22)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= levelSlice.y) return;
    uint chainIdx = levelSlice.x + tid;
    if (chainIdx >= params.numChains) return;
    bool enhancedEnabled = (enhancedParams.enabled & kRefEnhancedEnabled) != 0u;
    bool hasRestLimits = (enhancedParams.enabled & kRefEnhancedHasRestLimits) != 0u;
    if (params.deltaTime <= 0.0f || !enhancedEnabled) return;

    ReferenceChainDesc chain = chains[chainIdx];
    if (chain.asleep != 0u || chain.boneCount < 2u) return;
    uint2 protection = refProtectionRange(chain.enhancedFlags, enhancedParams);
    if (protection.x == protection.y) return;
    if ((chain.enhancedFlags & kRefChainHasRingNeighbors) == 0u) return;

    float4x4 parentWorldMatrix = (chain.parentDepBoneIndex != 0xFFFFFFFFu)
        ? (jointWorldMatrices[chain.parentDepBoneIndex] * chain.parentDepRelativePrefix)
        : chain.rootParentWorld;

    bool chainModified = false;

    // Unswung chain and its length so far, tracked only for a chain travel cap.
    bool capsTravel = joints[chain.boneStart].tipTravelFraction > 0.0f;
    float4x4 restParent = parentWorldMatrix;
    float restArc = 0.0f;

    for (uint j = 0u; j + 1u < chain.boneCount; ++j) {
        uint headIdx = chain.boneStart + j;
        uint tailIdx = headIdx + 1u;
        ReferenceJointDesc joint = joints[headIdx];
        SpringBoneCollisionAux aux = collisionAux[tailIdx];

        bool hasLeft = (aux.ringLeft < params.numBones);
        bool hasRight = (aux.ringRight < params.numBones);

        if (!capsTravel && !chainModified && !hasLeft && !hasRight) {
            parentWorldMatrix = jointWorldMatrices[headIdx] * joint.childRelativePrefix;
            continue;
        }

        float3 headT = (j == 0u) ? chain.rootLiveTranslation : joint.initialTranslation;
        float3 headS = (j == 0u) ? chain.rootLiveScale : joint.initialScale;
        float4x4 localInit = (j == 0u)
            ? refComposeTRS(headT, joint.initialLocalRotation, headS)
            : joint.initialLocalMatrix;
        float4x4 worldSpaceInitialMatrix = parentWorldMatrix * localInit;
        float3 headWorldPos = worldSpaceInitialMatrix[3].xyz;

        float3 restChildWorldPos = (worldSpaceInitialMatrix * float4(joint.initialLocalChildPos, 1.0f)).xyz;
        float boneLength = length(restChildWorldPos - headWorldPos);
        joint.angleLimit = refTravelAngle(joint.angleLimit, joint.maxDisplacement, boneLength);
        RefSwingLimit limit = refMakeSwingLimit(joint, worldSpaceInitialMatrix);
        if (capsTravel) {
            float4x4 restWorld = restParent * localInit;
            float3 restTail = (restWorld * float4(joint.initialLocalChildPos, 1.0f)).xyz;
            restArc += distance(restTail, restWorld[3].xyz);
            refSetChainTravel(limit, restTail - headWorldPos, boneLength, joint.tipTravelFraction * restArc);
            restParent = restWorld * joint.childRelativePrefix;
        }

        float3 rawAxis = (worldSpaceInitialMatrix * float4(joint.boneAxis, 0.0f)).xyz;
        float rawAxisLen = length(rawAxis);
        float3 worldSpaceBoneAxis = (rawAxisLen > 1e-7f)
            ? (rawAxis / rawAxisLen)
            : float3(0.0f, -1.0f, 0.0f);

        float3 baseTail = preChordWorldPos[tailIdx];
        float3 nextTail = chainModified
            ? refProjectTail(baseTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit)
            : baseTail;

        float syntheticHitRadius = max(joint.hitRadius, aux.syntheticRadius);
        bool segmentAdjusted = chainModified;

        if (hasLeft || hasRight) {
            float3 leftPos = hasLeft ? preChordWorldPos[aux.ringLeft] : float3(0.0f);
            float3 rightPos = hasRight ? preChordWorldPos[aux.ringRight] : float3(0.0f);
            float3 prevWorld = bonePosPrev[tailIdx];
            float3 pushedTail = nextTail;
            bool chordHit = false;

            for (uint si = protection.x; si < protection.y; ++si) {
                ReferenceSyntheticCollider col = syntheticColliders[si];
                if (col.shapeType != 2u) continue;
                bool ownBody = si < enhancedParams.numSyntheticColliders;
                float2 radii = refSyntheticRadii(
                    tailIdx, si, col.radius, syntheticHitRadius,
                    ownBody, hasRestLimits, enhancedParams, syntheticRestLimits);
                if (hasLeft && refResolveRingChordAgainstCapsule(pushedTail, prevWorld, leftPos, col, radii.x)) {
                    chordHit = true;
                }
                if (hasRight && refResolveRingChordAgainstCapsule(pushedTail, prevWorld, rightPos, col, radii.x)) {
                    chordHit = true;
                }
            }

            if (chordHit) {
                nextTail = refProjectTail(pushedTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit);
                segmentAdjusted = true;
            }
        }

        if (!segmentAdjusted) {
            parentWorldMatrix = jointWorldMatrices[headIdx] * joint.childRelativePrefix;
            continue;
        }

        // Preserve endpoint clearance against synthetic colliders after chord displacement.
        float3 prevWorld = bonePosPrev[tailIdx];
        for (uint si = protection.x; si < protection.y; ++si) {
            ReferenceSyntheticCollider col = syntheticColliders[si];
            bool ownBody = si < enhancedParams.numSyntheticColliders;
            float2 radii = refSyntheticRadii(
                tailIdx, si, col.radius, syntheticHitRadius,
                ownBody, hasRestLimits, enhancedParams, syntheticRestLimits);
            if (col.shapeType <= 1u) {
                refResolveSyntheticSphere(
                    nextTail, prevWorld, headWorldPos, boneLength,
                    worldSpaceBoneAxis, limit, syntheticHitRadius,
                    radii.x, radii.y, col, false, false);
            } else {
                refResolveSyntheticCapsule(
                    nextTail, prevWorld, headWorldPos, boneLength,
                    worldSpaceBoneAxis, limit, syntheticHitRadius,
                    radii.x, radii.y, col, false, false);
            }
        }

        if (refIsLimited(limit)) {
            nextTail = refProjectTail(nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, limit);
        }

        chainModified = true;

        float3 newCurrTailCenter = (chain.worldToCenter * float4(nextTail, 1.0f)).xyz;
        float3 updatedPrevTailCenter = refPrevTail[tailIdx];
        if (length(nextTail - baseTail) > 1e-7f) {
            float3 baseTailCenter = (chain.worldToCenter * float4(baseTail, 1.0f)).xyz;
            refApplyCenterVelocityCorrection(updatedPrevTailCenter, newCurrTailCenter, baseTailCenter);
        }

        refPrevTail[tailIdx] = updatedPrevTailCenter;
        refCurrTail[tailIdx] = newCurrTailCenter;
        bonePosCurr[tailIdx] = nextTail;
        outTailSnapshot[tailIdx] = updatedPrevTailCenter;
        outTailSnapshot[params.numBones + tailIdx] = newCurrTailCenter;
        outTailSnapshot[3u * params.numBones + tailIdx] = nextTail;

        float4x4 worldSpaceInitialMatrixInv = refInverseAffine(worldSpaceInitialMatrix);
        float3 localNextTail = (worldSpaceInitialMatrixInv * float4(nextTail, 1.0f)).xyz;
        float localLen = length(localNextTail);
        float4 newRot = joint.initialLocalRotation;
        if (localLen > 1e-7f) {
            float4 swing = springQuatFromTo(joint.boneAxis, localNextTail / localLen);
            newRot = normalize(springQuatMul(joint.initialLocalRotation, swing));
        }
        settledRotations[headIdx] = outRotations[headIdx] = newRot;

        float4x4 headLocalMatrix = refComposeTRS(headT, newRot, headS);
        float4x4 headWorldMatrix = parentWorldMatrix * headLocalMatrix;
        jointWorldMatrices[headIdx] = headWorldMatrix;
        parentWorldMatrix = headWorldMatrix * joint.childRelativePrefix;
    }

    if (chainModified) {
        uint lastIdx = chain.boneStart + chain.boneCount - 1u;
        jointWorldMatrices[lastIdx] = parentWorldMatrix * joints[lastIdx].initialLocalMatrix;
    }
}
