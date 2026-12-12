//
// Copyright 2025 Arkavo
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

// Sphere collision function with group filtering. Handles both the base
// "outside" collision (joint pushed out of the sphere) and the
// VRMC_springBone_extended_collider "inside" / containment collision
// (joint pushed back into the sphere when it tries to escape).
//
// CONTINUOUS COLLISION (#313): the joint's per-substep motion is the segment
// `prevPos → position`. Discrete collision tests only `position` (the substep
// END); a fast joint whose segment passes clean through an outside sphere lands
// OUTSIDE on the far side, so the endpoint test finds no penetration and the
// joint tunnels through. For outside spheres we therefore sweep the segment:
// if it ENTERS the inflated sphere (prev started outside, earliest entry t* in
// [0,1]) we clamp the joint to that entry surface. When the segment does not
// cleanly enter (e.g. prev already inside) we fall back to the discrete
// endpoint push-out, so shallow resting penetration behaves exactly as before.
float3 collideWithSphereFiltered(float3 prevPos, float3 position, float boneRadius,
                                  float syntheticBoneRadius,
                                  uint boneMask, uint sweptGroupMask,
                                  constant SphereCollider* spheres, uint numSpheres) {
    float3 result = position;
    const float epsilon = 1e-6;

    for (uint i = 0; i < numSpheres; i++) {
        SphereCollider sphere = spheres[i];

        // Skip if the bone and the collider share no collision group
        if ((boneMask & sphere.groupMask) == 0u) continue;

        if (sphere.inside != 0u) {
            // Containment: penetration when joint is escaping the sphere.
            // distance > radius - boneRadius means joint is past the inner
            // safe surface. Push it back toward the centre.
            float3 toCenter = result - sphere.center;
            float distance = length(toCenter);
            float penetration = distance + boneRadius - sphere.radius;
            if (penetration > 0.0 && distance > epsilon) {
                float3 inward = -toCenter / distance;  // toward centre
                result += inward * penetration;
            }
            continue;
        }

        // Outside collision (default). Inflated radius = sphere + bone.
        // Terminal VRM 1.0 cloth hem joints inherit parent hitRadius for the
        // synthetic group only (#478), keeping authored colliders spec-exact.
        bool isSynthetic = (sphere.groupMask & sweptGroupMask) != 0u;
        float effectiveBoneRadius = isSynthetic ? syntheticBoneRadius : boneRadius;
        float R = sphere.radius + effectiveBoneRadius;
        float3 toCenter = result - sphere.center;
        float distance = length(toCenter);

        if (distance < R) {
            // Endpoint rests INSIDE the sphere: discrete push-out along the
            // endpoint normal. Identical to the pre-CCD behaviour, so resting
            // and sliding contact (and the calibrated equilibrium) are
            // unchanged — the joint still slides tangentially along the
            // surface instead of being snapped back to its entry point.
            float penetration = R - distance;
            float3 outward = toCenter / max(distance, epsilon);
            result += outward * penetration * sphere.responseScale;
        } else {
            // Endpoint is OUTSIDE — discrete collision would see nothing. Sweep
            // the segment prevPos → result and, only if it TUNNELED through
            // (started outside, earliest entry t* ∈ [0,1]), stop the joint at
            // the entry surface. Solve |prevPos + t·d - C|² = R².
            //
            // Scoped (#313): only the SYNTHETIC augmented-collider group gets
            // continuous collision. Authored body spheres keep the discrete
            // endpoint test — clamping fast cloth joints against them deflects
            // stiff chains into adjacent geometry (the arm-swing re-entry
            // regression). Synthetic colliders exist precisely to stop tunneling,
            // so swept response is wanted there and nowhere else.
            float3 d = result - prevPos;
            float3 m = prevPos - sphere.center;
            float a = dot(d, d);
            float c = dot(m, m) - R * R;
            if (isSynthetic && a > epsilon && c > 0.0) {
                // Depth gate: only treat this as a tunnel worth clamping when
                // the joint CENTRE actually passes through the solid sphere
                // body (closest approach < sphere.radius), not merely grazes
                // the bone-inflated shell. A graze falls through to discrete
                // (a no-op here, endpoint is outside), so fast joints sliding
                // past nearby colliders are not snapped to the surface — that
                // spurious snap deflects stiff cloth chains into adjacent
                // geometry (the arm-swing re-entry regression, #313/#315).
                float tClose = clamp(-dot(m, d) / a, 0.0, 1.0);
                float3 closest = prevPos + tClose * d;
                float distClose = length(closest - sphere.center);
                if (distClose < sphere.radius) {
                    float b = 2.0 * dot(m, d);
                    float disc = b * b - 4.0 * a * c;
                    if (disc >= 0.0) {
                        float t = (-b - sqrt(disc)) / (2.0 * a);
                        if (t >= 0.0 && t <= 1.0) {
                            float3 contact = prevPos + t * d;
                            float3 toContact = contact - sphere.center;
                            float contactLen = length(toContact);
                            float3 n = (contactLen > epsilon) ? toContact / contactLen
                                                              : normalize(-d);
                            result = sphere.center + n * R;  // stop at entry surface
                        }
                    }
                }
            }
        }
    }

    return result;
}

// Closest point on the segment [a,b] to point p.
static float3 closestPointOnSegment(float3 p, float3 a, float3 b) {
    float3 ab = b - a;
    float abLenSq = dot(ab, ab);
    float t = (abLenSq > 1e-12) ? dot(p - a, ab) / abLenSq : 0.0;
    return a + clamp(t, 0.0, 1.0) * ab;
}

// Entry distance along unit `rdn` where ray `ro + s·rdn` first reaches a sphere
// (center, radius r), or -1 if it never does. `rdn` must be unit length.
static float raySphereEntryDist(float3 ro, float3 rdn, float3 center, float r) {
    float3 oc = ro - center;
    float b = dot(rdn, oc);
    float c = dot(oc, oc) - r * r;
    float h = b * b - c;
    if (h < 0.0) return -1.0;
    return -b - sqrt(h);  // nearest root (may be negative if the sphere is behind)
}

struct SegmentClosestPoints {
    float3 c1;
    float3 c2;
    float s;
    float t;
    float distSq;
};

// Closest points between segments [p1,q1] and [p2,q2]
// (Ericson, Real-Time Collision Detection §5.1.9). Used for both the capsule
// swept depth gate and skirt ring-span chord collision (#478).
static SegmentClosestPoints segmentSegmentClosest(float3 p1, float3 q1, float3 p2, float3 q2) {
    const float eps = 1e-9;
    float3 d1 = q1 - p1;
    float3 d2 = q2 - p2;
    float3 r = p1 - p2;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    float f = dot(d2, r);
    float s = 0.0;
    float t = 0.0;
    if (a <= eps && e <= eps) {
        s = 0.0;
        t = 0.0;
    } else if (a <= eps) {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else {
        float c = dot(d1, r);
        if (e <= eps) {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            s = (denom > eps) ? clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    float3 c1 = p1 + d1 * s;
    float3 c2 = p2 + d2 * t;
    float3 diff = c1 - c2;
    SegmentClosestPoints out;
    out.c1 = c1;
    out.c2 = c2;
    out.s = s;
    out.t = t;
    out.distSq = dot(diff, diff);
    return out;
}

static float segmentSegmentDistance(float3 p1, float3 q1, float3 p2, float3 q2) {
    return sqrt(segmentSegmentClosest(p1, q1, p2, q2).distSq);
}

// Swept point-vs-capsule entry distance (#313). Returns the distance along the
// UNIT direction `rdn` at which the ray `ro + s·rdn` first enters the capsule
// (axis pa..pb, radius r), or -1 if it never does. A swept point of radius
// boneRadius vs a capsule of radius capsuleRadius is a point-vs-capsule test at
// the inflated radius r = boneRadius + capsuleRadius — i.e. a ray vs a finite
// cylinder capped by two spheres. Adapted from Inigo Quilez's capsule
// intersection; `rdn` MUST be unit length so the spherical-cap quadratics (which
// assume dot(rdn,rdn)=1) are correct.
static float sweptCapsuleEntryDist(float3 ro, float3 rdn, float3 pa, float3 pb, float r) {
    float3 ba = pb - pa;
    float3 oa = ro - pa;
    float baba = dot(ba, ba);
    float bard = dot(ba, rdn);
    float baoa = dot(ba, oa);
    float rdoa = dot(rdn, oa);
    float oaoa = dot(oa, oa);
    float a = baba - bard * bard;
    // Ray (nearly) parallel to the axis: the cylinder-body solve is degenerate
    // (a → 0), so test the two end-cap spheres directly — otherwise an
    // axis-aligned joint tunnels straight through a cap undetected.
    if (a <= 1e-9) {
        float s0 = raySphereEntryDist(ro, rdn, pa, r);
        float s1 = raySphereEntryDist(ro, rdn, pb, r);
        float best = -1.0;
        if (s0 >= 0.0) best = s0;
        if (s1 >= 0.0 && (best < 0.0 || s1 < best)) best = s1;
        return best;
    }
    float b = baba * rdoa - baoa * bard;
    float c = baba * oaoa - baoa * baoa - r * r * baba;
    float h = b * b - a * c;
    if (h >= 0.0) {
        float s = (-b - sqrt(h)) / a;
        float y = baoa + s * bard;
        if (y > 0.0 && y < baba) return s;       // hit the cylinder body
        // Otherwise test the spherical cap nearest the hit.
        float3 oc = (y <= 0.0) ? oa : (ro - pb);
        float cb = dot(rdn, oc);
        float cc = dot(oc, oc) - r * r;
        float ch = cb * cb - cc;
        if (ch > 0.0) return -cb - sqrt(ch);
    }
    return -1.0;
}

// Pushes skirt bone `result` outward when the cloth ring chord [result, nbPos]
// intersects a synthetic outside capsule (#478). Uses an XPBD barycentric weight
// clamped to [0, 1]: 1.0 at mid-span (s = 0.5) so both adjacent chains clear the
// capsule in a single substep, tapering smoothly to 0 at s = 1.0 so contact near
// the neighbor does not spuriously yank this bone.
static void resolveRingChordAgainstCapsule(thread float3& result,
                                           float3 prevPos,
                                           float3 nbPos,
                                           CapsuleCollider capsule,
                                           float syntheticBoneRadius) {
    float R = capsule.radius + syntheticBoneRadius;
    SegmentClosestPoints cp = segmentSegmentClosest(result, nbPos, capsule.p0, capsule.p1);
    if (cp.distSq >= R * R) return;

    float oneMinusS = 1.0 - cp.s;
    float denom = oneMinusS * oneMinusS + cp.s * cp.s;
    float weight = clamp(oneMinusS / max(denom, 1e-6), 0.0, 1.0);
    if (weight <= 1e-4) return;

    float dist = sqrt(cp.distSq);
    float penetration = R - dist;
    float3 outward;
    if (dist > 1e-5) {
        outward = (cp.c1 - cp.c2) / dist;
    } else {
        float3 fb = prevPos - cp.c2;
        float fbLen = length(fb);
        outward = (fbLen > 1e-5) ? (fb / fbLen) : float3(0.0, 0.0, 1.0);
    }
    result += outward * (penetration * weight * capsule.responseScale);
}

// Capsule collision function with group filtering. Like the sphere kernel, the
// SYNTHETIC augmented group (#309) additionally gets continuous (swept)
// collision (#313) and skirt ring-span chord collision (#478): when a joint
// tunnels clean through an outside capsule in one substep (endpoint lands
// outside), it is clamped to the entry surface; for skirt ring joints, the two
// adjacent circumferential chords are also tested against synthetic outside
// capsules using the immutable pre-capsule snapshot positions. Authored capsules
// keep the discrete endpoint test — see CLAUDE.md §4.
float3 collideWithCapsuleFiltered(float3 prevPos, float3 position, float boneRadius,
                                   float syntheticBoneRadius,
                                   uint boneMask, uint sweptGroupMask,
                                   uint ringLeft, uint ringRight, uint numBones,
                                   device const float3* snapshotPositions,
                                   constant CapsuleCollider* capsules, uint numCapsules) {
    float3 result = position;
    const float epsilon = 1e-6;

    for (uint i = 0; i < numCapsules; i++) {
        CapsuleCollider capsule = capsules[i];

        // Skip if the bone and the collider share no collision group
        if ((boneMask & capsule.groupMask) == 0u) continue;

        float3 closestPoint = closestPointOnSegment(result, capsule.p0, capsule.p1);
        float3 toClosest = result - closestPoint;
        float distance = length(toClosest);

        if (capsule.inside != 0u) {
            // Containment: joint must stay inside the swept-sphere volume.
            float penetration = distance + boneRadius - capsule.radius;
            if (penetration > 0.0 && distance > epsilon) {
                float3 inward = -toClosest / distance;
                result += inward * penetration;
            }
            continue;
        }

        // Outside collision (default). Inflated radius = capsule + bone.
        bool isSynthetic = (capsule.groupMask & sweptGroupMask) != 0u;
        float effectiveBoneRadius = isSynthetic ? syntheticBoneRadius : boneRadius;
        float R = capsule.radius + effectiveBoneRadius;

        if (distance < R) {
            // Endpoint rests INSIDE: discrete push-out along the endpoint
            // normal. Identical to the pre-CCD behaviour (sliding preserved).
            float penetration = R - distance;
            float3 outward = toClosest / max(distance, epsilon);
            result += outward * penetration * capsule.responseScale;
        } else if (isSynthetic) {
            // Endpoint OUTSIDE — discrete sees nothing. Sweep prevPos → result
            // against the inflated capsule (synthetic group only) and, if it
            // tunneled through, stop the joint at the entry surface.
            float3 seg = result - prevPos;
            float segLen = length(seg);
            // Depth gate (mirror of the sphere path, CLAUDE.md §4): only clamp
            // when the joint CENTRE actually passes through the SOLID capsule
            // body (closest approach of the swept path to the axis <
            // capsule.radius), not merely grazes the bone-inflated shell. A
            // spurious snap on a graze deflects stiff cloth chains into adjacent
            // geometry (the arm-swing re-entry regression, #313/#315).
            float axisApproach = segmentSegmentDistance(prevPos, result,
                                                        capsule.p0, capsule.p1);
            if (segLen > epsilon && axisApproach < capsule.radius) {
                float3 rdn = seg / segLen;
                float sHit = sweptCapsuleEntryDist(prevPos, rdn, capsule.p0, capsule.p1, R);
                if (sHit >= 0.0 && sHit <= segLen) {
                    float3 contact = prevPos + rdn * sHit;
                    // Re-project to the surface along the axis normal for a clean
                    // resting position (contact is on the R-surface already).
                    float3 axisPt = closestPointOnSegment(contact, capsule.p0, capsule.p1);
                    float3 toAxis = contact - axisPt;
                    float axisLen = length(toAxis);
                    float3 n = (axisLen > epsilon) ? toAxis / axisLen : normalize(-seg);
                    result = axisPt + n * R;
                }
            }
        }
    }

    // Skirt ring-span chord collision (#478): closes circumferential open-air gaps
    // between sparse radial skirt chains against synthetic outside capsules (hands,
    // forearms, legs). Runs only on tagged skirt ring joints; reads immutable
    // pre-capsule snapshot positions so there is zero data race across SIMD groups.
    bool hasLeft = (ringLeft < numBones);
    bool hasRight = (ringRight < numBones);
    if (hasLeft || hasRight) {
        float3 leftPos = hasLeft ? snapshotPositions[ringLeft] : float3(0.0);
        float3 rightPos = hasRight ? snapshotPositions[ringRight] : float3(0.0);
        for (uint i = 0; i < numCapsules; i++) {
            CapsuleCollider capsule = capsules[i];
            if (capsule.inside != 0u) continue;
            if ((capsule.groupMask & sweptGroupMask) == 0u) continue;
            if ((boneMask & capsule.groupMask) == 0u) continue;
            if (hasLeft) {
                resolveRingChordAgainstCapsule(result, prevPos, leftPos, capsule, syntheticBoneRadius);
            }
            if (hasRight) {
                resolveRingChordAgainstCapsule(result, prevPos, rightPos, capsule, syntheticBoneRadius);
            }
        }
    }

    return result;
}

// Plane collision function with group filtering
float3 collideWithPlaneFiltered(float3 position, float boneRadius, uint boneMask,
                                 constant PlaneCollider* planes, uint numPlanes) {
    float3 result = position;

    for (uint i = 0; i < numPlanes; i++) {
        PlaneCollider plane = planes[i];

        // Skip if the bone and the collider share no collision group
        if ((boneMask & plane.groupMask) == 0u) continue;

        // Distance from bone to plane (negative if below plane)
        float3 toPoint = result - plane.point;
        float distance = dot(toPoint, plane.normal) - boneRadius;

        if (distance < 0.0) {
            // Push bone out of plane
            result += plane.normal * (-distance);
        }
    }

    return result;
}

// POST-COLLISION VELOCITY CORRECTION (#313 tunneling, #382 coast-off).
//
// Verlet velocity is implicit: v = bonePosCurr - bonePosPrev. The collision
// kernels push bonePosCurr out of a collider. `bonePosPrev[id]` was frozen
// earlier this substep by predict (`bonePosPrev[id] = oldCurr`), so v already
// encodes this substep's pre-collision motion.
//
// Two corrections, both along the push n = normalize(newPos - oldPos):
//
// 1. The push itself is a position projection, not motion. Leaving prev behind
//    adds the whole correction to v, so a joint that was resting or moving
//    inward leaves contact with outward speed and coasts off the surface for
//    several frames (#382). Carry prev by the same correction first; v is then
//    exactly the pre-push velocity.
// 2. Cancel any remaining INWARD component (vn < 0). Otherwise a joint that
//    drove into the collider tunnels straight back in on the next substep and
//    the corrective impulse overshoots (#313).
//
// Tangential velocity is unchanged, and outward pre-push velocity is kept but
// not increased by the push. No-op when there was no push (correction ≈ 0).
static void applyVelocityCorrection(thread float3& prevPos,
                                    float3 newPos, float3 oldPos) {
    float3 correction = newPos - oldPos;
    float corrLen = length(correction);
    if (corrLen < 1e-7) return;
    float3 n = correction / corrLen;
    prevPos += correction;
    float vn = dot(newPos - prevPos, n);
    if (vn < 0.0) {
        prevPos += n * vn;
    }
}

constant uint springSpanContact = 1u << 1;

// Discrete contact along a spring span. The parent is frozen for this
// dispatch. A kinematic anchor cannot absorb any of the correction.
static void resolveSpringSpan(thread float3& child, float3 parent, bool anchored,
                              float3 a, float3 b, float radius, float response) {
    SegmentClosestPoints cp = segmentSegmentClosest(parent, child, a, b);
    if (cp.distSq >= radius * radius || cp.s <= 0.0f || cp.s >= 1.0f) return;
    float dist = sqrt(cp.distSq);
    float3 normal;
    if (dist > 1e-6f) {
        normal = (cp.c1 - cp.c2) / dist;
    } else {
        float3 axis = child - parent;
        float3 side = cross(axis, b - a);
        if (dot(side, side) < 1e-12f) {
            side = cross(axis, abs(axis.x) > abs(axis.y) ? float3(0, 1, 0) : float3(1, 0, 0));
        }
        normal = normalize(side);
    }
    child += normal * ((radius - dist) * response * (anchored ? 1.0f : cp.s));
}

kernel void springBoneCollideSpheres(
    device float3* bonePosCurr [[buffer(1)]],
    constant BoneParams* boneParams [[buffer(2)]],
    constant SphereCollider* sphereColliders [[buffer(5)]],
    constant SpringBoneParams& globalParams [[buffer(3)]],
    device float3* bonePosPrev [[buffer(0)]],
    constant uint& sweptGroupMask [[buffer(15)]],
    constant uint* boneChainIndex [[buffer(16)]],
    constant uint* chainSleep [[buffer(17)]],
    device const float3* parentPosCurr [[buffer(19)]],
    constant SpringBoneCollisionAux* collisionAux [[buffer(20)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= globalParams.numBones || globalParams.numSpheres == 0) return;
    if (chainSleep[boneChainIndex[id]] != 0) return;
    // Skip root bones — they are kinematic (driven by animation), and writing
    // collision pushes into bonePosCurr[root] corrupts the kinematic kernel's
    // velocity history on the next substep.
    if (boneParams[id].parentIndex == 0xFFFFFFFFu) return;

    float boneRadius = boneParams[id].radius;
    float syntheticBoneRadius = max(boneRadius, collisionAux[id].syntheticRadius);
    uint boneMask = boneParams[id].colliderGroupMask;
    float3 oldPos = bonePosCurr[id];
    float3 prevForSweep = bonePosPrev[id];
    float3 newPos = collideWithSphereFiltered(prevForSweep, oldPos, boneRadius, syntheticBoneRadius,
                                              boneMask, sweptGroupMask,
                                              sphereColliders, globalParams.numSpheres);
    if ((collisionAux[id].flags & springSpanContact) != 0u) {
        uint parent = boneParams[id].parentIndex;
        bool anchored = boneParams[parent].parentIndex == 0xFFFFFFFFu;
        for (uint i = 0; i < globalParams.numSpheres; ++i) {
            SphereCollider c = sphereColliders[i];
            if (c.inside != 0u || (c.groupMask & boneMask) == 0u) continue;
            float radius = (c.groupMask & sweptGroupMask) != 0u ? syntheticBoneRadius : boneRadius;
            resolveSpringSpan(newPos, parentPosCurr[parent], anchored, c.center, c.center,
                              c.radius + radius, c.responseScale);
        }
    }
    bonePosCurr[id] = newPos;
    float3 prevPos = bonePosPrev[id];
    applyVelocityCorrection(prevPos, newPos, oldPos);
    bonePosPrev[id] = prevPos;
}

kernel void springBoneCollideCapsules(
    device float3* bonePosCurr [[buffer(1)]],
    constant BoneParams* boneParams [[buffer(2)]],
    constant CapsuleCollider* capsuleColliders [[buffer(6)]],
    constant SpringBoneParams& globalParams [[buffer(3)]],
    device float3* bonePosPrev [[buffer(0)]],
    constant uint& sweptGroupMask [[buffer(15)]],
    constant uint* boneChainIndex [[buffer(16)]],
    constant uint* chainSleep [[buffer(17)]],
    device const float3* parentPosCurr [[buffer(19)]],
    constant SpringBoneCollisionAux* collisionAux [[buffer(20)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= globalParams.numBones || globalParams.numCapsules == 0) return;
    if (chainSleep[boneChainIndex[id]] != 0) return;
    if (boneParams[id].parentIndex == 0xFFFFFFFFu) return;

    float boneRadius = boneParams[id].radius;
    SpringBoneCollisionAux aux = collisionAux[id];
    float syntheticBoneRadius = max(boneRadius, aux.syntheticRadius);
    uint boneMask = boneParams[id].colliderGroupMask;
    float3 oldPos = bonePosCurr[id];
    float3 prevForSweep = bonePosPrev[id];
    float3 newPos = collideWithCapsuleFiltered(prevForSweep, oldPos, boneRadius, syntheticBoneRadius,
                                               boneMask, sweptGroupMask,
                                               aux.ringLeft, aux.ringRight, globalParams.numBones,
                                               parentPosCurr,
                                               capsuleColliders, globalParams.numCapsules);
    if ((collisionAux[id].flags & springSpanContact) != 0u) {
        uint parent = boneParams[id].parentIndex;
        bool anchored = boneParams[parent].parentIndex == 0xFFFFFFFFu;
        for (uint i = 0; i < globalParams.numCapsules; ++i) {
            CapsuleCollider c = capsuleColliders[i];
            if (c.inside != 0u || (c.groupMask & boneMask) == 0u) continue;
            float radius = (c.groupMask & sweptGroupMask) != 0u ? syntheticBoneRadius : boneRadius;
            resolveSpringSpan(newPos, parentPosCurr[parent], anchored, c.p0, c.p1,
                              c.radius + radius, c.responseScale);
        }
    }
    bonePosCurr[id] = newPos;
    float3 prevPos = bonePosPrev[id];
    applyVelocityCorrection(prevPos, newPos, oldPos);
    bonePosPrev[id] = prevPos;
}

kernel void springBoneCollidePlanes(
    device float3* bonePosCurr [[buffer(1)]],
    constant BoneParams* boneParams [[buffer(2)]],
    constant PlaneCollider* planeColliders [[buffer(7)]],
    constant SpringBoneParams& globalParams [[buffer(3)]],
    device float3* bonePosPrev [[buffer(0)]],
    constant uint* boneChainIndex [[buffer(16)]],
    constant uint* chainSleep [[buffer(17)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= globalParams.numBones || globalParams.numPlanes == 0) return;
    if (chainSleep[boneChainIndex[id]] != 0) return;
    if (boneParams[id].parentIndex == 0xFFFFFFFFu) return;

    float boneRadius = boneParams[id].radius;
    uint groupMask = boneParams[id].colliderGroupMask;
    float3 oldPos = bonePosCurr[id];
    float3 newPos = collideWithPlaneFiltered(oldPos, boneRadius, groupMask,
                                             planeColliders, globalParams.numPlanes);
    bonePosCurr[id] = newPos;
    float3 prevPos = bonePosPrev[id];
    applyVelocityCorrection(prevPos, newPos, oldPos);
    bonePosPrev[id] = prevPos;
}
