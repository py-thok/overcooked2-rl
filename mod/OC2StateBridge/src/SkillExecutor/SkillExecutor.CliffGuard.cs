using System;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Unified pure-physics forward rollout safety solver, travelator continuity compensation,
    /// BFS sinking-floor escape, idle survival reflex, and dash envelope guard.
    /// Single source of truth shared by NavigateToward, close-range servo, OP_RAW_MOVE, WAIT, and ComputeRawMoveOk.
    /// </summary>
    public static partial class SkillExecutor
    {
        private static readonly float[] _steerDegs = new float[] { 30f, -30f, 60f, -60f, 90f, -90f, 120f, -120f, 150f, -150f, 180f };
        private static readonly float[] _unstickDegs = new float[] { 60f, -60f, 85f, -85f, 30f, -30f };
        private static readonly float[] _slideDists = new float[] { 0.45f, 0.65f, 0.85f, 1.20f, 1.45f };
        private static readonly float[] _ledgeProbeDists = new float[] { 0.35f, 0.65f };
        private static readonly Vector3[] _rawMoveDirs8 = new Vector3[]
        {
            new Vector3(0f, 0f, 1f),
            new Vector3(0.70710678f, 0f, 0.70710678f),
            new Vector3(1f, 0f, 0f),
            new Vector3(0.70710678f, 0f, -0.70710678f),
            new Vector3(0f, 0f, -1f),
            new Vector3(-0.70710678f, 0f, -0.70710678f),
            new Vector3(-1f, 0f, 0f),
            new Vector3(-0.70710678f, 0f, 0.70710678f),
        };

        private struct ChefMoveCtx
        {
            public GameObject Pgo;
            public Vector3 PPos;
            public Vector3 RbVel;
            public float RbVelY;
            public int SelfGid;
            public Vector2 SelfFVel;
            public IMovingSurface CurSurf;
            public IMovingSurface PrevSurf;
            public Vector2 LiveTv;
            public float BaseY;
            public bool HasExactHere;
            public float RunSpd;
            public bool OnSinking;
            public int Lm;
            public int Om;
        }

        private static ChefMoveCtx BuildChefMoveCtx(GameObject pgo)
        {
            ChefMoveCtx ctx = new ChefMoveCtx();
            ctx.Pgo = pgo;
            ctx.PPos = pgo.transform.position;
            StateExtractor.GetPhysicsMasks(out ctx.Lm, out ctx.Om);
            ctx.OnSinking = StateExtractor.IsPointOnSinkingFloor(ctx.PPos, ctx.Lm);
            if (ctx.OnSinking) return ctx;
            Rigidbody rb = pgo.GetComponent<Rigidbody>();
            if (rb != null)
            {
                Vector3 v = rb.velocity;
                ctx.RbVel = new Vector3(v.x, 0f, v.z);
                ctx.RbVelY = v.y;
            }
            StateExtractor.GetChefFloorMotion(pgo, out ctx.SelfGid, out ctx.SelfFVel);
            StateExtractor.GetChefSurfaceState(pgo, out ctx.CurSurf, out ctx.PrevSurf, out ctx.LiveTv);
            float fy;
            ctx.HasExactHere = StateExtractor.TryGetFloorY(ctx.PPos, ctx.PPos.y, ctx.Lm, out fy);
            if (!ctx.HasExactHere) StateExtractor.TrySnapToFloor(ctx.PPos, ctx.Lm, out fy);
            ctx.BaseY = fy;
            ctx.RunSpd = ChefRunSpeed(pgo);
            return ctx;
        }

        // Zero-GC BFS buffers for sinking-floor escape (0.6m cells, handles L-shaped bridges).
        private const int ESC_MAX_NODES = 64;
        private static readonly int[] _escQx = new int[ESC_MAX_NODES];
        private static readonly int[] _escQz = new int[ESC_MAX_NODES];
        private static readonly float[] _escQy = new float[ESC_MAX_NODES];
        private static readonly int[] _escFirstDirX = new int[ESC_MAX_NODES];
        private static readonly int[] _escFirstDirZ = new int[ESC_MAX_NODES];
        private static readonly int[] _escSeen = new int[ESC_MAX_NODES * 4];
        private static readonly int[] _escDx = new int[] { 1, -1, 0, 0 };
        private static readonly int[] _escDz = new int[] { 0, 0, 1, -1 };

        private static float ChefRunSpeed(GameObject pgo)
        {
            if (pgo == null) return 5.0f;
            PlayerControls pc = pgo.GetComponent<PlayerControls>();
            return (pc != null && pc.Movement != null) ? Mathf.Max(pc.Movement.RunSpeed, 1f) : 5.0f;
        }

        /// <summary>
        /// Live travelator velocity from Unity's SurfaceMovable (with fallback when standing still at spawn).
        /// </summary>
        internal static Vector2 GetLiveChefTravelatorVel(GameObject pgo, Vector2 fallbackTv)
        {
            IMovingSurface curS, prevS;
            Vector2 liveVel;
            StateExtractor.GetChefSurfaceState(pgo, out curS, out prevS, out liveVel);
            return (liveVel.sqrMagnitude > 0.04f) ? liveVel : fallbackTv;
        }

        private static bool IsOpenChasmPoint(Vector3 pt, float refY, int lm, int om)
        {
            return StateExtractor.IsPointOpenChasm(pt, refY, lm, om);
        }

        private static bool IsOpenChasmPointMoving(Vector3 pt, float refY, int lm, int om, int selfGid, Vector2 selfFVel, float lookaheadSec)
        {
            return StateExtractor.IsPointOpenChasmMoving(pt, refY, lm, om, selfGid, selfFVel, lookaheadSec);
        }

        private static float BaseFloorY(Vector3 pPos, int lm)
        {
            float fy;
            if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out fy)) return fy;
            StateExtractor.TrySnapToFloor(pPos, lm, out fy);
            return fy;
        }

        /// <summary>
        /// Solves exact Overcooked! 2 unit-circle travelator compensation: `|s * desiredDir - tv| = runSpd`.
        /// Returns false if no forward solution exists without overspeeding (> 7.2 m/s on fast belts).
        /// </summary>
        private static bool TryCompensateTravelator(Vector3 desiredDir, Vector2 tv, float runSpd, out Vector3 unitCmd)
        {
            unitCmd = desiredDir;
            float tv2 = tv.sqrMagnitude;
            if (tv2 <= 0.04f) return true;
            float tvMag = Mathf.Sqrt(tv2);
            float dDotTv = desiredDir.x * tv.x + desiredDir.z * tv.y;
            float disc = dDotTv * dDotTv + runSpd * runSpd - tv2;
            if (disc < 0f) return false;
            float s = dDotTv + Mathf.Sqrt(disc);
            if (s <= 0.25f || (tvMag >= 2.5f && s > 7.2f)) return false;
            float ux = s * desiredDir.x - tv.x;
            float uz = s * desiredDir.z - tv.y;
            float um = Mathf.Sqrt(ux * ux + uz * uz);
            if (um <= 1e-3f) return false;
            unitCmd = new Vector3(ux / um, 0f, uz / um);
            return true;
        }

        /// <summary>
        /// Unified short-horizon forward kinematic rollout matching Overcooked! 2 physics 1:1:
        ///   - Any non-zero command executes at full `runSpd` (ControlAxis normalizes inputs).
        ///   - Travelator velocity carries `m_surface -> m_prevSurface` continuity across 90-deg bends.
        ///   - Oblique solid-barrier hits slide tangentially (`v - dot(v,n)*n`) at full speed.
        ///   - Chasm checks include ±0.20m capsule shoulders and Galilean moving-floor lookahead.
        /// </summary>
        private static bool IsRolloutSafe(
            Vector3 startPos, float baseY, Vector3 cmdDir, Vector3 curRbVel,
            float runSpd, int lm, int om, int selfGid, Vector2 selfFVel,
            IMovingSurface initSurf, IMovingSurface initPrevSurf, Vector2 initLiveTv,
            float horizonSec, bool allowStaticStay = true)
        {
            bool hasCmd = (cmdDir.sqrMagnitude > 1e-4f);
            Vector3 vCmd = hasCmd ? (cmdDir.normalized * runSpd) : Vector3.zero;
            bool onPilotPlat = (selfGid != 0 && StateExtractor.IsPilotPlatformId(selfGid));

            // Fast exit for truly stationary chef on solid floor when commanding zero.
            if (!hasCmd && curRbVel.sqrMagnitude <= 0.12f && initLiveTv.sqrMagnitude <= 0.09f)
            {
                if (allowStaticStay && selfFVel.sqrMagnitude <= 0.04f) return true;
                return !IsOpenChasmPointMoving(startPos, baseY, lm, om, selfGid, selfFVel, horizonSec);
            }

            const float dtSim = 0.08f;
            int nSteps = Mathf.Clamp(Mathf.CeilToInt(horizonSec / dtSim), 1, 5);
            Vector3 pos = new Vector3(startPos.x, baseY, startPos.z);
            IMovingSurface curSurf = initSurf;
            IMovingSurface prevSurf = initPrevSurf;
            float curY = baseY;
            bool hasInitBelt = (initSurf != null || initLiveTv.sqrMagnitude > 0.04f);
            // Unity's rb.velocity is WORLD-frame (v_self + v_belt): subtract live belt velocity so
            // s=0 never double-counts belt speed when predicting coasting or braking rollouts.
            Vector3 relRbVel = hasInitBelt
                ? new Vector3(curRbVel.x - initLiveTv.x, 0f, curRbVel.z - initLiveTv.y)
                : curRbVel;
            bool sceneHasTrav = StateExtractor.SceneHasTravelators || initSurf != null || initPrevSurf != null;
            bool haveCachedFloor = false;
            Collider cachedFloorCol = null;
            float cachedFloorY = baseY;

            for (int s = 0; s < nSteps; s++)
            {
                float tLook = (s + 1) * dtSim;
                Vector2 beltVel = Vector2.zero;
                if (sceneHasTrav)
                {
                    if (s == 0 && initSurf != null)
                    {
                        beltVel = initLiveTv;
                    }
                    else if (haveCachedFloor)
                    {
                        IMovingSurface nextSurf;
                        beltVel = StateExtractor.EvalTravelatorOnCol(cachedFloorCol, pos, cachedFloorY, curSurf, prevSurf, out nextSurf);
                        if (nextSurf != curSurf)
                        {
                            prevSurf = curSurf;
                            curSurf = nextSurf;
                        }
                    }
                    else
                    {
                        IMovingSurface nextSurf;
                        float hitY;
                        beltVel = StateExtractor.ProbeTravelatorVelWithPrev(pos, curY, curSurf, prevSurf, lm, out nextSurf, out hitY);
                        if (nextSurf != curSurf)
                        {
                            prevSurf = curSurf;
                            curSurf = nextSurf;
                        }
                        if (Mathf.Abs(hitY - curY) <= 0.80f) curY = hitY;
                    }
                    // On fast belts (>=1.8 m/s), never trust an instant 90-deg bend to cancel straight carry-over:
                    // Overcooked! 2 GroundCast/SurfaceMovable lag carries chefs straight past the tile border (~0.8-1.6m).
                    // Roll out along initLiveTv AND also check the seam-transition vector (vCmd + probedBelt)!
                    if (s > 0 && initLiveTv.sqrMagnitude >= 3.24f)
                    {
                        Vector2 probedBelt = beltVel;
                        beltVel = initLiveTv;
                        if (hasCmd && (probedBelt - initLiveTv).sqrMagnitude > 2.25f)
                        {
                            Vector3 vAlt = new Vector3(vCmd.x + probedBelt.x, 0f, vCmd.z + probedBelt.y);
                            float aSpd = vAlt.magnitude;
                            if (aSpd > 0.35f)
                            {
                                Vector3 aDir = vAlt / aSpd;
                                float aDist = aSpd * dtSim + 0.24f;
                                float aWall = StateExtractor.DistanceToSolidBarrier(pos, aDir, aDist, curY, om);
                                if (aDist <= aWall && IsOpenChasmPointMoving(
                                    new Vector3(pos.x + aDir.x * aDist, curY, pos.z + aDir.z * aDist),
                                    curY, lm, om, selfGid, selfFVel, tLook))
                                    return false;
                            }
                        }
                    }
                }
                haveCachedFloor = false;
                cachedFloorCol = null;

                // Pure command-side chasm check on fast belts (belt field vanishes off-tile).
                if (s == 0 && hasCmd && beltVel.sqrMagnitude > 1.0f)
                {
                    Vector3 cUnit = vCmd / runSpd;
                    float cWall = StateExtractor.DistanceToSolidBarrier(pos, cUnit, 0.78f, curY, om);
                    if (0.50f <= cWall && IsOpenChasmPointMoving(
                        new Vector3(pos.x + cUnit.x * 0.50f, curY, pos.z + cUnit.z * 0.50f),
                        curY, lm, om, selfGid, selfFVel, 0.14f))
                        return false;
                    Vector3 cPerp = new Vector3(-cUnit.z, 0f, cUnit.x);
                    if (0.55f <= cWall && (
                        IsOpenChasmPointMoving(new Vector3(pos.x + cUnit.x * 0.55f + cPerp.x * 0.18f, curY, pos.z + cUnit.z * 0.55f + cPerp.z * 0.18f), curY, lm, om, selfGid, selfFVel, 0.16f) ||
                        IsOpenChasmPointMoving(new Vector3(pos.x + cUnit.x * 0.55f - cPerp.x * 0.18f, curY, pos.z + cUnit.z * 0.55f - cPerp.z * 0.18f), curY, lm, om, selfGid, selfFVel, 0.16f)))
                        return false;
                    if (0.75f <= cWall && IsOpenChasmPointMoving(
                        new Vector3(pos.x + cUnit.x * 0.75f, curY, pos.z + cUnit.z * 0.75f),
                        curY, lm, om, selfGid, selfFVel, 0.18f))
                        return false;
                }

                // Step 0 blends relative residual momentum (turn/dash lag); later steps reach steady setpoint.
                Vector3 vSelf = vCmd;
                if (s == 0 && relRbVel.sqrMagnitude > 0.25f)
                {
                    float w = hasCmd ? 0.50f : ((curRbVel.sqrMagnitude > 36f) ? 0.70f : 0.45f);
                    vSelf = vCmd * (1f - w) + relRbVel * w;
                }
                Vector3 vStep = new Vector3(vSelf.x + beltVel.x, 0f, vSelf.z + beltVel.y);
                float spd = vStep.magnitude;
                if (spd <= 0.15f)
                {
                    if (IsOpenChasmPointMoving(pos, curY, lm, om, selfGid, selfFVel, tLook))
                        return false;
                    continue;
                }

                Vector3 vDir = vStep / spd;
                Vector3 perp = new Vector3(-vDir.z, 0f, vDir.x);
                float stepDist = spd * dtSim;
                float noseMargin = (s == nSteps - 1) ? (onPilotPlat ? 0.36f : 0.28f) : 0.18f;
                float probeDist = stepDist + noseMargin;

                // Center + ±0.24m capsule shoulder barrier rays so oblique counter/rail corner slides are caught.
                Vector3 wallNC, wallNL, wallNR;
                float wallC = StateExtractor.DistanceToSolidBarrier(pos, vDir, probeDist, curY, om, out wallNC);
                Vector3 pL = new Vector3(pos.x + perp.x * 0.24f, curY, pos.z + perp.z * 0.24f);
                Vector3 pR = new Vector3(pos.x - perp.x * 0.24f, curY, pos.z - perp.z * 0.24f);
                float shMax = Mathf.Max(probeDist, 0.85f);
                float wallL = StateExtractor.DistanceToSolidBarrier(pL, vDir, shMax, curY, om, out wallNL);
                float wallR = StateExtractor.DistanceToSolidBarrier(pR, vDir, shMax, curY, om, out wallNR);

                Vector3 hitNorm = Vector3.zero;
                float hitDist = 1e9f;
                if (wallC <= probeDist && wallNC.sqrMagnitude > 0.25f) { hitDist = wallC; hitNorm = wallNC; }
                if (wallL <= shMax && wallNL.sqrMagnitude > 0.25f && wallL < hitDist) { hitDist = wallL; hitNorm = wallNL; }
                if (wallR <= shMax && wallNR.sqrMagnitude > 0.25f && wallR < hitDist) { hitDist = wallR; hitNorm = wallNR; }

                if (hitNorm.sqrMagnitude > 0.25f)
                {
                    float vn = vDir.x * hitNorm.x + vDir.z * hitNorm.z;
                    Vector3 slide = new Vector3(vDir.x - vn * hitNorm.x, 0f, vDir.z - vn * hitNorm.z);
                    float sm = slide.magnitude;
                    if (vn < -0.15f && sm > 0.20f)
                    {
                        Vector3 sDir = slide / sm;
                        Vector3 sPerp = new Vector3(-sDir.z, 0f, sDir.x);
                        float maxSlide = Mathf.Clamp((nSteps - s) * stepDist + noseMargin, 0.85f, 1.45f);
                        float sWall = StateExtractor.DistanceToSolidBarrier(pos, sDir, maxSlide, curY, om);
                        for (int k = 0; k < _slideDists.Length; k++)
                        {
                            float sd = _slideDists[k];
                            if (sd > maxSlide || sd > sWall) break;
                            Vector3 sPt = new Vector3(pos.x + sDir.x * sd, curY, pos.z + sDir.z * sd);
                            if (IsOpenChasmPointMoving(sPt, curY, lm, om, selfGid, selfFVel, tLook))
                                return false;
                            if (k <= 2 && (
                                IsOpenChasmPointMoving(new Vector3(sPt.x + sPerp.x * 0.20f, curY, sPt.z + sPerp.z * 0.20f), curY, lm, om, selfGid, selfFVel, tLook) ||
                                IsOpenChasmPointMoving(new Vector3(sPt.x - sPerp.x * 0.20f, curY, sPt.z - sPerp.z * 0.20f), curY, lm, om, selfGid, selfFVel, tLook)))
                                return false;
                        }
                    }
                }

                if (wallC <= probeDist && wallNC.sqrMagnitude > 0.25f)
                {
                    float adv = Mathf.Max(0f, wallC - 0.10f);
                    Vector3 hitPt = new Vector3(pos.x + vDir.x * adv, curY, pos.z + vDir.z * adv);
                    if (adv > 0.05f && IsOpenChasmPointMoving(hitPt, curY, lm, om, selfGid, selfFVel, tLook))
                        return false;
                    pos = hitPt;
                    continue;
                }

                // Sub-step midpoint check when moving > 0.40m in 0.08s (e.g. 11 m/s on fast belts) so no gap is skipped.
                if (stepDist > 0.40f)
                {
                    float half = 0.5f * stepDist;
                    Vector3 midPt = new Vector3(pos.x + vDir.x * half, curY, pos.z + vDir.z * half);
                    if (IsOpenChasmPointMoving(midPt, curY, lm, om, selfGid, selfFVel, tLook - 0.5f * dtSim) ||
                        IsOpenChasmPointMoving(new Vector3(midPt.x + perp.x * 0.20f, curY, midPt.z + perp.z * 0.20f), curY, lm, om, selfGid, selfFVel, tLook - 0.5f * dtSim) ||
                        IsOpenChasmPointMoving(new Vector3(midPt.x - perp.x * 0.20f, curY, midPt.z - perp.z * 0.20f), curY, lm, om, selfGid, selfFVel, tLook - 0.5f * dtSim))
                        return false;
                }

                // Check advPt (+ endPt on final step or fast-belt/dash steps where stepDist > 0.45m) + ±0.20m shoulders.
                // On intermediate walking steps (stepDist <= 0.45m), the next step's advPt is <=0.45m ahead (narrower than
                // any >=0.55m chasm), so skipping intermediate endPt saves 3 raycasts/rollout with zero safety loss.
                Vector3 advPt = new Vector3(pos.x + vDir.x * stepDist, curY, pos.z + vDir.z * stepDist);
                bool advHasExact;
                float advFy;
                Collider advCol;
                if (StateExtractor.IsPointOpenChasmMovingWithFloor(advPt, curY, lm, om, selfGid, selfFVel, tLook, out advHasExact, out advFy, out advCol))
                    return false;
                if (s == nSteps - 1 || stepDist > 0.45f)
                {
                    Vector3 endPt = new Vector3(pos.x + vDir.x * probeDist, curY, pos.z + vDir.z * probeDist);
                    if (IsOpenChasmPointMoving(endPt, curY, lm, om, selfGid, selfFVel, tLook))
                        return false;
                }
                if (stepDist <= wallL && IsOpenChasmPointMoving(new Vector3(pL.x + vDir.x * stepDist, curY, pL.z + vDir.z * stepDist), curY, lm, om, selfGid, selfFVel, tLook))
                    return false;
                if (stepDist <= wallR && IsOpenChasmPointMoving(new Vector3(pR.x + vDir.x * stepDist, curY, pR.z + vDir.z * stepDist), curY, lm, om, selfGid, selfFVel, tLook))
                    return false;

                if (advHasExact)
                {
                    if (Mathf.Abs(advFy - curY) <= 0.80f) curY = advFy;
                    haveCachedFloor = true;
                    cachedFloorCol = advCol;
                    cachedFloorY = curY;
                }
                pos = new Vector3(advPt.x, curY, advPt.z);
            }
            return true;
        }

        private static bool TryFindLedgeRecovery(
            ref ChefMoveCtx ctx, Vector3 desiredDir, out Vector3 recDir)
        {
            recDir = Vector3.zero;
            // Don't hijack upward stair/ramp launches (e.g. s_wizard_5_5 arched bridges) or chefs already on exact floor.
            if (ctx.HasExactHere || ctx.RbVelY > 2.5f) return false;
            Vector3 pPos = ctx.PPos;
            int lm = ctx.Lm, om = ctx.Om;

            Vector3 bestSafe = Vector3.zero;
            float bestSafeScore = -1e9f;
            Vector3 bestAny = Vector3.zero;
            float bestAnyScore = -1e9f;
            Vector3 pref = (desiredDir.sqrMagnitude > 1e-4f) ? desiredDir.normalized :
                ((ctx.LiveTv.sqrMagnitude > 0.25f) ? new Vector3(-ctx.LiveTv.x, 0f, -ctx.LiveTv.y).normalized : Vector3.zero);
            for (int di = 0; di < _ledgeProbeDists.Length; di++)
            {
                float pd = _ledgeProbeDists[di];
                for (int i = 0; i < 8; i++)
                {
                    Vector3 bDir = _rawMoveDirs8[i];
                    Vector3 bPt = new Vector3(pPos.x + bDir.x * pd, pPos.y, pPos.z + bDir.z * pd);
                    float bFy;
                    if (!StateExtractor.TryGetFloorY(bPt, pPos.y, lm, out bFy) ||
                        bFy < pPos.y - 0.55f || bFy > pPos.y + 0.85f ||
                        StateExtractor.HasSolidObstacleAtPublic(bPt, bFy, om) ||
                        IsOpenChasmPoint(new Vector3(bPt.x, bFy, bPt.z), bFy, lm, om))
                        continue;
                    float score = -pd + (pref.sqrMagnitude > 1e-4f ? 0.4f * (bDir.x * pref.x + bDir.z * pref.z) : 0f);
                    if (score > bestAnyScore) { bestAnyScore = score; bestAny = bDir; }
                    if (IsRolloutSafe(bPt, bFy, bDir, ctx.RbVel, ctx.RunSpd, lm, om, ctx.SelfGid, ctx.SelfFVel, ctx.CurSurf, ctx.PrevSurf, ctx.LiveTv, 0.24f)
                        && score > bestSafeScore)
                    {
                        bestSafeScore = score;
                        bestSafe = bDir;
                    }
                }
            }
            if (bestSafeScore > -1e8f) { recDir = bestSafe; return true; }
            if (bestAnyScore > -1e8f) { recDir = bestAny; return true; }
            return false;
        }

        /// <summary>
        /// Single unified move selector for NavigateToward, close-range servo, OP_RAW_MOVE, and portal/lift walks.
        /// Returns false only when NO safe command exists (caller should StopStalled).
        /// </summary>
        private static bool ChooseSafeMove(
            GameObject pgo, ChefTask t, Vector3 desiredDir, bool allowCoast, bool allowSteer, bool fastNav,
            out float moveX, out float moveZ)
        {
            moveX = 0f;
            moveZ = 0f;
            if (pgo == null) return false;
            ChefMoveCtx ctx = BuildChefMoveCtx(pgo);
            return ChooseSafeMoveWithCtx(ref ctx, t, desiredDir, allowCoast, allowSteer, fastNav, out moveX, out moveZ);
        }

        private static bool ChooseSafeMoveWithCtx(
            ref ChefMoveCtx ctx, ChefTask t, Vector3 desiredDir, bool allowCoast, bool allowSteer, bool fastNav,
            out float moveX, out float moveZ)
        {
            moveX = 0f;
            moveZ = 0f;
            Vector3 pPos = ctx.PPos;
            int lm = ctx.Lm, om = ctx.Om;

            if (ctx.OnSinking)
            {
                Vector3 esc;
                if (TryFindSinkingEscapeDir(pPos, lm, om, out esc))
                {
                    moveX = esc.x; moveZ = esc.z;
                    return true;
                }
                return false;
            }

            Vector3 rbVel = ctx.RbVel;
            int selfGid = ctx.SelfGid; Vector2 selfFVel = ctx.SelfFVel;
            IMovingSurface curSurf = ctx.CurSurf, prevSurf = ctx.PrevSurf; Vector2 liveTv = ctx.LiveTv;
            float baseY = ctx.BaseY;
            float runSpd = ctx.RunSpd;
            bool onLiveTrav = (liveTv.sqrMagnitude > 0.25f);
            float horizon = (rbVel.sqrMagnitude > 36f) ? 0.40f : ((fastNav || onLiveTrav || rbVel.sqrMagnitude > 12.96f) ? 0.32f : 0.24f);

            Vector3 desNorm = (desiredDir.sqrMagnitude > 1e-4f) ? desiredDir.normalized : Vector3.zero;
            Vector3 ledgeRec;
            if (TryFindLedgeRecovery(ref ctx, desNorm, out ledgeRec))
            {
                moveX = ledgeRec.x; moveZ = ledgeRec.z;
                return true;
            }
            if (desNorm.sqrMagnitude < 1e-4f)
            {
                // Idle survival: check coasting/momentum stop, receding moving floor, or counter-belt hold.
                if (IsRolloutSafe(pPos, baseY, Vector3.zero, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                    return true;
                if (selfFVel.sqrMagnitude > 0.25f)
                {
                    Vector3 fDir = new Vector3(selfFVel.x, 0f, selfFVel.y).normalized;
                    if (IsRolloutSafe(pPos, baseY, fDir, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                    {
                        moveX = fDir.x; moveZ = fDir.z;
                        return true;
                    }
                }
                if (onLiveTrav)
                {
                    Vector3 negTv = new Vector3(-liveTv.x, 0f, -liveTv.y).normalized;
                    if (IsRolloutSafe(pPos, baseY, negTv, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                    {
                        moveX = negTv.x; moveZ = negTv.z;
                        return true;
                    }
                }
                Vector3 revV = (rbVel.sqrMagnitude > 3.24f) ? (-rbVel.normalized) : Vector3.zero;
                if (revV.sqrMagnitude > 1e-4f && IsRolloutSafe(pPos, baseY, revV, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                {
                    moveX = revV.x; moveZ = revV.z;
                    return true;
                }
                return false;
            }

            // 1. On fast travelators, prefer safe coasting (0,0) when aligned downstream to avoid 11 m/s overspeed.
            if (onLiveTrav && allowCoast && liveTv.sqrMagnitude >= 3.24f)
            {
                float cosBelt = (desNorm.x * liveTv.x + desNorm.z * liveTv.y) / liveTv.magnitude;
                if (cosBelt > 0.25f && IsRolloutSafe(pPos, baseY, Vector3.zero, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                    return true;
            }

            // 2. Primary candidate (unit-circle travelator-compensated if on belt).
            Vector3 primaryCmd = desNorm;
            bool primaryOk = true;
            if (onLiveTrav)
                primaryOk = TryCompensateTravelator(desNorm, liveTv, runSpd, out primaryCmd);
            if (primaryOk)
                primaryOk = IsRolloutSafe(pPos, baseY, primaryCmd, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon);

            // Capsule corner-snag unstick: if stuck >=0.18s while primary cmd looks clear, sidestep around oblique railing/post.
            if (primaryOk && allowSteer && liveTv.sqrMagnitude < 12.25f && t != null && t.StallTimer >= 0.18f)
            {
                for (int si = 0; si < _unstickDegs.Length; si++)
                {
                    float rad = _unstickDegs[si] * Mathf.Deg2Rad;
                    float cs = Mathf.Cos(rad), sn = Mathf.Sin(rad);
                    Vector3 sDes = new Vector3(desNorm.x * cs - desNorm.z * sn, 0f, desNorm.x * sn + desNorm.z * cs);
                    Vector3 sCmd = sDes;
                    if (onLiveTrav && !TryCompensateTravelator(sDes, liveTv, runSpd, out sCmd))
                        sCmd = sDes;
                    Vector3 sPerp = new Vector3(-sDes.z, 0f, sDes.x);
                    if (IsRolloutSafe(pPos, baseY, sCmd, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon) &&
                        StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), sDes, 0.65f, baseY, om) > 0.65f &&
                        StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x + sPerp.x * 0.30f, baseY, pPos.z + sPerp.z * 0.30f), sDes, 0.55f, baseY, om) > 0.55f &&
                        StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x - sPerp.x * 0.30f, baseY, pPos.z - sPerp.z * 0.30f), sDes, 0.55f, baseY, om) > 0.55f)
                    {
                        moveX = sCmd.x; moveZ = sCmd.z;
                        return true;
                    }
                }
            }

            if (primaryOk)
            {
                moveX = primaryCmd.x; moveZ = primaryCmd.z;
                return true;
            }

            if (!allowSteer)
            {
                // Still check safe zero-stop / belt-coast for OP_RAW_MOVE on fast belts.
                if (onLiveTrav && IsRolloutSafe(pPos, baseY, Vector3.zero, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                    return true;
                return false;
            }

            // 3. On fast belts, prefer safe coast (0,0) before steering hard into inner 90-deg corner seams.
            if (onLiveTrav && IsRolloutSafe(pPos, baseY, Vector3.zero, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                return true;

            // 4. Unified 11-angle steering search (prefers unobstructed lane > 0.55m from solid walls).
            Vector3 fallbackCmd = Vector3.zero;
            bool hasFallback = false;
            for (int si = 0; si < _steerDegs.Length; si++)
            {
                float rad = _steerDegs[si] * Mathf.Deg2Rad;
                float cs = Mathf.Cos(rad), sn = Mathf.Sin(rad);
                Vector3 candDes = new Vector3(desNorm.x * cs - desNorm.z * sn, 0f, desNorm.x * sn + desNorm.z * cs);
                Vector3 candCmd = candDes;
                if (onLiveTrav && !TryCompensateTravelator(candDes, liveTv, runSpd, out candCmd))
                {
                    // Never fall back to raw downstream command on fast belts (>=2.5 m/s) -> 10-11 m/s launch!
                    if (liveTv.sqrMagnitude >= 6.25f) continue;
                    candCmd = candDes;
                }
                if (!IsRolloutSafe(pPos, baseY, candCmd, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                    continue;
                if (StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), candDes, 0.55f, baseY, om) > 0.55f)
                {
                    moveX = candCmd.x; moveZ = candCmd.z;
                    return true;
                }
                if (!hasFallback)
                {
                    fallbackCmd = candCmd;
                    hasFallback = true;
                }
            }
            if (hasFallback)
            {
                moveX = fallbackCmd.x; moveZ = fallbackCmd.z;
                return true;
            }

            // 5. Last-resort safe reverse brake / counter-belt hold.
            if (rbVel.sqrMagnitude > 36f)
            {
                Vector3 revV = -rbVel.normalized;
                if (IsRolloutSafe(pPos, baseY, revV, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                {
                    moveX = revV.x; moveZ = revV.z;
                    return true;
                }
            }
            if (onLiveTrav)
            {
                Vector3 negTv = new Vector3(-liveTv.x, 0f, -liveTv.y).normalized;
                if (IsRolloutSafe(pPos, baseY, negTv, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                {
                    moveX = negTv.x; moveZ = negTv.z;
                    return true;
                }
            }
            if (rbVel.sqrMagnitude > 3.24f && IsRolloutSafe(pPos, baseY, Vector3.zero, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon))
                return true;
            return false;
        }

        /// <summary>Single source of truth for ComputeRawMoveOk (exact parity with OP_RAW_MOVE execution, querying chef context ONCE for all 8 dirs).</summary>
        internal static int ComputeRawMoveOkMask(GameObject pgo)
        {
            if (pgo == null) return 0xFF;
            ChefMoveCtx ctx = BuildChefMoveCtx(pgo);
            if (ctx.OnSinking)
            {
                Vector3 esc;
                return TryFindSinkingEscapeDir(ctx.PPos, ctx.Lm, ctx.Om, out esc) ? 0xFF : 0;
            }
            int bits = 0;
            for (int i = 0; i < 8; i++)
            {
                float mx, mz;
                if (ChooseSafeMoveWithCtx(ref ctx, null, _rawMoveDirs8[i], true, false, true, out mx, out mz))
                    bits |= (1 << i);
            }
            return bits;
        }

        internal static bool CanExecuteRawMove(GameObject pgo, Vector3 pos, Vector3 dir, out float mx, out float mz)
        {
            return ChooseSafeMove(pgo, null, dir, true, false, true, out mx, out mz);
        }

        /// <summary>Thin compatibility wrapper for IsSafeStepDirection callers (bank-edge & portal/lift checks).</summary>
        internal static bool IsSafeStepDirection(Vector3 pPos, Vector3 dir, bool fastNav, GameObject pgo = null, bool tightCreep = false)
        {
            if (dir.sqrMagnitude < 1e-4f) return true;
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            int selfGid = 0; Vector2 selfFVel = Vector2.zero;
            IMovingSurface curSurf = null, prevSurf = null; Vector2 liveTv = Vector2.zero;
            Vector3 rbVel = Vector3.zero;
            float runSpd = 5.0f;
            if (pgo != null)
            {
                StateExtractor.GetChefFloorMotion(pgo, out selfGid, out selfFVel);
                StateExtractor.GetChefSurfaceState(pgo, out curSurf, out prevSurf, out liveTv);
                Rigidbody rb = pgo.GetComponent<Rigidbody>();
                if (rb != null) rbVel = new Vector3(rb.velocity.x, 0f, rb.velocity.z);
                runSpd = ChefRunSpeed(pgo);
            }
            float baseY = BaseFloorY(pPos, lm);
            float horizon = tightCreep ? 0.16f : (fastNav ? 0.32f : 0.24f);
            return IsRolloutSafe(pPos, baseY, dir, rbVel, runSpd, lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon);
        }

        private static bool IsThrowHoldSafe(GameObject pgo, Vector3 pPos, int lm, int om)
        {
            int selfGid; Vector2 selfFVel;
            StateExtractor.GetChefFloorMotion(pgo, out selfGid, out selfFVel);
            if (selfGid != 0 && StateExtractor.IsPilotPlatformId(selfGid) && selfFVel.sqrMagnitude > 0.25f)
                return false;
            IMovingSurface curSurf, prevSurf; Vector2 liveTv;
            StateExtractor.GetChefSurfaceState(pgo, out curSurf, out prevSurf, out liveTv);
            Rigidbody rb = pgo.GetComponent<Rigidbody>();
            Vector3 rbVel = (rb != null) ? new Vector3(rb.velocity.x, 0f, rb.velocity.z) : Vector3.zero;
            float baseY = BaseFloorY(pPos, lm);
            float horizon = (liveTv.sqrMagnitude >= 12.25f) ? 0.40f : 0.28f;
            return IsRolloutSafe(pPos, baseY, Vector3.zero, rbVel, ChefRunSpeed(pgo), lm, om, selfGid, selfFVel, curSurf, prevSurf, liveTv, horizon);
        }

        private static void ApplyIdleSurvivalOrStop(int idx, GameObject pgo, PlayerControls pc)
        {
            if (pgo == null || StateExtractor.IsChefIncapacitated(pgo) || StateExtractor.IsChefTeleporting(pgo)
                || (pc != null && !pc.enabled))
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                return;
            }
            float mx, mz;
            if (ChooseSafeMove(pgo, null, Vector3.zero, true, false, false, out mx, out mz))
                InputInjector.ApplyWorldMove(idx, mx, mz, false, false, false);
            else
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
        }

        private static void StopStalled(int idx, ChefTask t)
        {
            t.Status = "stalled";
            t.Phase = 3;
            t.AimingThrow = false;
            t.EarlyStopTrigger = true;
            GameObject[] pls = StateExtractor.GetPlayersCached(false);
            if (pls != null && idx >= 0 && idx < pls.Length && pls[idx] != null)
                ApplyIdleSurvivalOrStop(idx, pls[idx], pls[idx].GetComponent<PlayerControls>());
            else
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
        }

        /// <summary>
        /// Full 6.6m x 2.2m dash safety envelope along ACTUAL physical dash direction (`fwd`).
        /// Forbids dashing onto fast travelators, steep staircases, or while already moving > 6.5 m/s.
        /// </summary>
        private static bool IsSafeDashPath(GameObject pgo, Vector3 pPos, Vector3 fwdDir)
        {
            if (pgo != null)
            {
                Rigidbody rb = pgo.GetComponent<Rigidbody>();
                if (rb != null && (rb.velocity.x * rb.velocity.x + rb.velocity.z * rb.velocity.z) > 42.25f)
                    return false;
            }
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            float baseY = BaseFloorY(pPos, lm);
            Vector3 perp = new Vector3(-fwdDir.z, 0f, fwdDir.x);
            float prevY = baseY;
            for (int step = 1; step <= 12; step++)
            {
                float d = step * 0.55f;
                Vector3 pt = new Vector3(pPos.x + fwdDir.x * d, baseY, pPos.z + fwdDir.z * d);
                if (IsOpenChasmPoint(pt, baseY, lm, om)) return false;
                if (step <= 8)
                {
                    float fy; Vector2 tv;
                    byte fl = StateExtractor.ProbeCellFast(pt, prevY, lm, om, out fy, out tv);
                    if ((fl & 16) != 0 && tv.sqrMagnitude > 1.0f) return false;
                    if (step <= 6)
                    {
                        if ((fl & 1) == 0) return false;
                        if (Mathf.Abs(fy - prevY) > 0.22f || Mathf.Abs(fy - baseY) > 0.35f) return false;
                        prevY = fy;
                    }
                }
                if (IsOpenChasmPoint(new Vector3(pt.x + perp.x * 0.65f, baseY, pt.z + perp.z * 0.65f), baseY, lm, om)) return false;
                if (IsOpenChasmPoint(new Vector3(pt.x - perp.x * 0.65f, baseY, pt.z - perp.z * 0.65f), baseY, lm, om)) return false;
                if ((step & 1) == 0)
                {
                    if (IsOpenChasmPoint(new Vector3(pt.x + perp.x * 1.10f, baseY, pt.z + perp.z * 1.10f), baseY, lm, om)) return false;
                    if (IsOpenChasmPoint(new Vector3(pt.x - perp.x * 1.10f, baseY, pt.z - perp.z * 1.10f), baseY, lm, om)) return false;
                }
            }
            return true;
        }

        private static void CheckStall(ChefTask t, Vector3 pPos, float dt)
        {
            t.StallTimer += dt;
            if ((pPos - t.StallRefPos).magnitude >= 0.14f)
            {
                t.StallRefPos = pPos;
                t.StallTimer = 0f;
            }
            else if (t.StallTimer >= 0.42f)
            {
                StopStalled(t == _tasks[0] ? 0 : 1, t);
            }
        }

        /// <summary>
        /// Zero-GC BFS escape from sinking floors/bridges (handles L-shaped retracting bridges that straight rays miss).
        /// </summary>
        private static bool TryFindSinkingEscapeDir(Vector3 pPos, int lm, int om, out Vector3 outDir)
        {
            outDir = Vector3.zero;
            const float step = 0.60f;
            int head = 0, tail = 0, seenCnt = 0;
            _escQx[tail] = 0; _escQz[tail] = 0; _escQy[tail] = pPos.y;
            _escFirstDirX[tail] = 0; _escFirstDirZ[tail] = 0;
            tail++;
            _escSeen[seenCnt++] = 0;

            while (head < tail)
            {
                int cx = _escQx[head], cz = _escQz[head];
                float cy = _escQy[head];
                int fx = _escFirstDirX[head], fz = _escFirstDirZ[head];
                head++;

                for (int d = 0; d < 4; d++)
                {
                    int nx = cx + _escDx[d];
                    int nz = cz + _escDz[d];
                    if (Mathf.Abs(nx) > 12 || Mathf.Abs(nz) > 12) continue;
                    int key = ((nx + 32) << 6) | (nz + 32);
                    bool dup = false;
                    for (int si = 0; si < seenCnt; si++) { if (_escSeen[si] == key) { dup = true; break; } }
                    if (dup) continue;
                    if (seenCnt < _escSeen.Length) _escSeen[seenCnt++] = key;

                    Vector3 pt = new Vector3(pPos.x + nx * step, cy, pPos.z + nz * step);
                    int nfx = (head == 1) ? _escDx[d] : fx;
                    int nfz = (head == 1) ? _escDz[d] : fz;

                    float fy;
                    if (StateExtractor.TryGetFloorY(pt, cy, lm, out fy) &&
                        fy >= cy - 0.85f && fy <= cy + 0.90f &&
                        !StateExtractor.HasSolidObstacleAtPublic(pt, fy, om) &&
                        !IsOpenChasmPoint(new Vector3(pt.x, fy, pt.z), fy, lm, om))
                    {
                        outDir = new Vector3(nfx, 0f, nfz).normalized;
                        return true;
                    }
                    if (tail < ESC_MAX_NODES && StateExtractor.HasAnyFloorIncludingSinking(pt, cy, lm)
                        && !StateExtractor.HasSolidObstacleAtPublic(pt, cy, om))
                    {
                        _escQx[tail] = nx; _escQz[tail] = nz; _escQy[tail] = cy;
                        _escFirstDirX[tail] = nfx; _escFirstDirZ[tail] = nfz;
                        tail++;
                    }
                }
            }
            return false;
        }
    }
}
