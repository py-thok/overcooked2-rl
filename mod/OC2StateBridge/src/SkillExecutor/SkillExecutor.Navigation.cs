using System;
using System.Collections.Generic;
using System.Text;
using BepInEx.Logging;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Zero-GC 15x15 local dynamic PhysX A* planner, Pure-Pursuit NavigateToward with global reach-graph Dijkstra fallback, and throw LOS / stand-point search.
    /// </summary>
    public static partial class SkillExecutor
    {
        // Zero-GC local A* scratch arrays (15x15 centered grid @ 0.85m cell size = 12.7m x 12.7m)
        private const int GRID_R = 7;
        private const int GRID_N = 15; // 2*GRID_R + 1
        private const float CELL_SZ = 0.85f;
        private static readonly byte[] _gWalk = new byte[GRID_N * GRID_N];     // 0=unknown, 1=walkable, 2=blocked
        private static readonly byte[] _gSeam = new byte[GRID_N * GRID_N];     // 1=bridged narrow seam (prefer solid floor)
        private static readonly float[] _gY = new float[GRID_N * GRID_N];
        private static readonly float[] _gTravX = new float[GRID_N * GRID_N];
        private static readonly float[] _gTravZ = new float[GRID_N * GRID_N];
        private static readonly float[] _gScore = new float[GRID_N * GRID_N];
        private static readonly float[] _fScore = new float[GRID_N * GRID_N];
        private static readonly int[] _parent = new int[GRID_N * GRID_N];
        private static readonly byte[] _state = new byte[GRID_N * GRID_N];     // 0=unseen, 1=open, 2=closed
        private static readonly int[] _openList = new int[GRID_N * GRID_N];


        private static readonly int[] _dx4 = new int[4] { 1, -1, 0, 0 };
        private static readonly int[] _dz4 = new int[4] { 0, 0, 1, -1 };


        private static void NavigateToward(int idx, ChefTask t, GameObject pgo, PlayerControls pc,
            Vector3 goalPos, GameObject mate, float dt, bool allowDash, bool walkOntoGoal)
        {
            Vector3 pPos = pgo.transform.position;
            float dyGoalNow = goalPos.y - pPos.y;
            bool goalSameFloor = walkOntoGoal
                ? (dyGoalNow >= -0.45f && dyGoalNow <= 1.45f)
                : (dyGoalNow >= -0.55f && dyGoalNow <= 0.82f);
            if (t.Elapsed >= t.NextPlanTime || t.WaypointCount == 0 || t.WaypointIdx >= t.WaypointCount
                || (t.StallTimer >= 0.18f && t.Elapsed >= t.NextPlanTime - 0.30f))
            {
                float dGoalXZ = (goalPos - pPos).XZ().magnitude;
                bool usedGlobal = false;
                // Prefer local 15x15 A* (teammate-aware + bridged-seam penalty) for short/medium same-floor moves,
                // and the unified 0.6m reach-graph Dijkstra for long paths (>4m), cross-floor routes, or fallback.
                if (dGoalXZ > 4.0f || !goalSameFloor)
                {
                    int reachWpCount;
                    if (StateExtractor.TryPlanReachPath(idx, pPos, goalPos, walkOntoGoal, t.Waypoints, out reachWpCount) && reachWpCount > 0)
                    {
                        t.WaypointCount = reachWpCount;
                        t.WaypointIdx = 0;
                        t.PathReachedGoal = true;
                        usedGlobal = true;
                    }
                }
                if (!usedGlobal)
                {
                    Vector3 farMate = new Vector3(999f, 0f, 999f);
                    bool localClipped = false;
                    PlanLocalAStar(t, pPos, goalPos, mate != null ? mate.transform.position : farMate, walkOntoGoal, out localClipped);
                    if (mate != null && !t.PathReachedGoal && (!goalSameFloor || dGoalXZ > 1.85f))
                    {
                        PlanLocalAStar(t, pPos, goalPos, farMate, walkOntoGoal, out localClipped);
                    }
                    if (!t.PathReachedGoal && (!goalSameFloor || dGoalXZ > (walkOntoGoal ? 1.15f : 1.85f)))
                    {
                        int reachWpCount;
                        if (StateExtractor.TryPlanReachPath(idx, pPos, goalPos, walkOntoGoal, t.Waypoints, out reachWpCount) && reachWpCount > 0)
                        {
                            t.WaypointCount = reachWpCount;
                            t.WaypointIdx = 0;
                            t.PathReachedGoal = true;
                        }
                        else if (localClipped)
                        {
                            t.PathReachedGoal = true;
                        }
                    }
                }
                float replanDt = (!StateExtractor.HasActiveMovingFloors() && t.StallTimer < 0.16f) ? 0.64f : 0.40f;
                t.NextPlanTime = t.Elapsed + replanDt;
            }

            // NEVER fall back blindly to `wp = goalPos` across a chasm or vertical retaining wall!
            if (t.WaypointCount == 0 || t.WaypointIdx >= t.WaypointCount)
            {
                float dNow = (goalPos - pPos).XZ().magnitude;
                if (!t.PathReachedGoal && (!goalSameFloor || dNow > 1.85f))
                {
                    StopStalled(idx, t);
                    return;
                }
            }

            ChefMoveCtx ctx = BuildChefMoveCtx(pgo);
            Vector3 wp = goalPos;
            // Pure-pursuit waypoint advancement: tighten capture radius (and disable passed-skip)
            // at sharp 90-deg turns (INCLUDING Waypoints[0] right after replan!) so chefs never cut
            // diagonally across narrow 1.20m bridge/travelator inner chasm corners!
            bool onTravWp = (ctx.LiveTv.sqrMagnitude > 0.25f);
            while (t.WaypointCount > 0 && t.WaypointIdx < t.WaypointCount)
            {
                wp = t.Waypoints[t.WaypointIdx];
                Vector3 dwp = wp - pPos; dwp.y = 0f;
                bool isSharpCorner = false;
                if (t.WaypointIdx + 1 < t.WaypointCount)
                {
                    Vector3 prevRef = (t.WaypointIdx > 0) ? t.Waypoints[t.WaypointIdx - 1] : t.StartPos;
                    Vector3 sPrev = wp - prevRef; sPrev.y = 0f;
                    Vector3 sNext = t.Waypoints[t.WaypointIdx + 1] - wp; sNext.y = 0f;
                    if (sPrev.sqrMagnitude > 0.04f && sNext.sqrMagnitude > 0.04f &&
                        Vector3.Dot(sPrev.normalized, sNext.normalized) < 0.50f)
                    {
                        isSharpCorner = true;
                    }
                }
                bool passed = false;
                if (!isSharpCorner && t.WaypointIdx + 1 < t.WaypointCount)
                {
                    Vector3 seg = t.Waypoints[t.WaypointIdx + 1] - wp; seg.y = 0f;
                    if (Vector3.Dot(seg, pPos - wp) > 0f && dwp.magnitude < 1.15f) passed = true;
                }
                float capR = isSharpCorner ? (onTravWp ? 0.25f : 0.35f) : 0.65f;
                if (dwp.magnitude < capR || passed)
                {
                    t.WaypointIdx++;
                    continue;
                }
                break;
            }
            if (t.WaypointCount > 0 && t.WaypointIdx >= t.WaypointCount)
            {
                if (!t.PathReachedGoal && (goalPos - pPos).XZ().magnitude > 1.85f)
                {
                    StopStalled(idx, t);
                    return;
                }
                wp = goalPos;
            }

            Vector3 dir = wp - pPos;
            dir.y = 0f;
            float dmag = dir.magnitude;
            if (dmag > 1e-4f) dir /= dmag;
            else dir = Vector3.zero;

            float mx, mz;
            if (!ChooseSafeMoveWithCtx(ref ctx, t, dir, true, true, true, out mx, out mz))
            {
                StopStalled(idx, t);
                return;
            }

            // Optional clean straight-run dash ONLY when tightly aligned (<10 deg), NOT on a moving/sinking/travelator floor,
            // AND entire 6.6m x 2.2m envelope along ACTUAL `fwd` is safe!
            // Cheap geometric gates first so 95% of frames skip IsStandingOnMovingOrSinkingFloor raycast completely.
            bool doDash = false;
            if (allowDash && !onTravWp && !ctx.OnSinking && (mx * mx + mz * mz) > 0.8f && pc != null && !pc.IsDashing()
                && (t.WaypointCount - t.WaypointIdx >= 3))
            {
                Vector3 toGoal = goalPos - pPos; toGoal.y = 0f;
                if (toGoal.sqrMagnitude > 12.25f)
                {
                    Vector3 fwd3 = pgo.transform.forward; fwd3.y = 0f;
                    float fm = fwd3.magnitude;
                    if (fm > 1e-4f)
                    {
                        fwd3 /= fm;
                        float cosAlign = fwd3.x * mx + fwd3.z * mz;
                        if (cosAlign > 0.985f && !StateExtractor.IsStandingOnMovingOrSinkingFloor(pPos, ctx.Lm)
                            && IsSafeDashPath(pgo, pPos, fwd3))
                            doDash = true;
                    }
                }
            }

            InputInjector.ApplyWorldMove(idx, mx, mz, false, false, doDash);
            CheckStall(t, pPos, dt);
        }


        private static void PlanLocalAStar(ChefTask t, Vector3 startPos, Vector3 goalPos, Vector3 matePos, bool walkOntoGoal, out bool clippedAtWindow)
        {
            clippedAtWindow = false;
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);

            int total = GRID_N * GRID_N;
            for (int i = 0; i < total; i++)
            {
                _gWalk[i] = 0;
                _gSeam[i] = 0;
                _gScore[i] = 1e9f;
                _fScore[i] = 1e9f;
                _parent[i] = -1;
                _state[i] = 0;
            }

            int sIdx = GRID_R * GRID_N + GRID_R;
            _gWalk[sIdx] = 1;
            float startFloorY = startPos.y;
            Vector2 startTv;
            StateExtractor.ProbeCellFast(startPos, startPos.y, lm, om, out startFloorY, out startTv);
            if (Mathf.Abs(startFloorY - startPos.y) > 0.90f)
                StateExtractor.TrySnapToFloor(startPos, lm, out startFloorY);
            _gY[sIdx] = startFloorY;
            _gTravX[sIdx] = startTv.x;
            _gTravZ[sIdx] = startTv.y;
            _gScore[sIdx] = 0f;

            // Clamp goal into local grid coordinates
            int gx = Mathf.Clamp(GRID_R + Mathf.RoundToInt((goalPos.x - startPos.x) / CELL_SZ), 0, GRID_N - 1);
            int gz = Mathf.Clamp(GRID_R + Mathf.RoundToInt((goalPos.z - startPos.z) / CELL_SZ), 0, GRID_N - 1);
            int gIdx = gz * GRID_N + gx;

            float minDyGoal = walkOntoGoal ? -0.45f : -0.55f;
            float maxDyGoal = walkOntoGoal ? 1.45f : 0.82f;

            _fScore[sIdx] = 0.5f * (Mathf.Abs(gx - GRID_R) + Mathf.Abs(gz - GRID_R));
            _state[sIdx] = 1;
            _openList[0] = sIdx;
            int openCount = 1;

            int bestNode = sIdx;
            float bestDist = 1e9f;
            bool bestYOk = false;
            float bestAnyScore = 1e9f;
            int bestAnyNode = sIdx;
            float startGoalDist = (goalPos - startPos).XZ().magnitude;
            float startDyGoal = goalPos.y - startFloorY;
            bool startYOk = (startDyGoal >= minDyGoal && startDyGoal <= maxDyGoal);
            if (walkOntoGoal || startGoalDist > 2.35f || !StateExtractor.IsGoalAcrossOpenChasm(new Vector3(startPos.x, startFloorY, startPos.z), goalPos, lm, om))
            {
                bestAnyScore = startGoalDist + 3.0f * Mathf.Abs(startDyGoal);
                if (startYOk) { bestDist = startGoalDist; bestYOk = true; }
            }
            int expanded = 0;

            while (openCount > 0 && expanded < 140)
            {
                int bestOpenPos = 0;
                float bestF = _fScore[_openList[0]];
                for (int i = 1; i < openCount; i++)
                {
                    float f = _fScore[_openList[i]];
                    if (f < bestF) { bestF = f; bestOpenPos = i; }
                }
                int cur = _openList[bestOpenPos];
                _openList[bestOpenPos] = _openList[--openCount];
                _state[cur] = 2;
                expanded++;

                int cx = cur % GRID_N;
                int cz = cur / GRID_N;
                float curY = _gY[cur];
                Vector3 curWorld = new Vector3(
                    startPos.x + (cx - GRID_R) * CELL_SZ,
                    curY,
                    startPos.z + (cz - GRID_R) * CELL_SZ);
                float dGoal = (goalPos - curWorld).XZ().magnitude;
                float dyGoal = goalPos.y - curY;
                bool yOk = (dyGoal >= minDyGoal && dyGoal <= maxDyGoal);
                bool acrossChasm = (!walkOntoGoal && dGoal <= 2.35f &&
                    StateExtractor.IsGoalAcrossOpenChasm(curWorld, goalPos, lm, om));
                if (!acrossChasm)
                {
                    float score3d = dGoal + 3.0f * Mathf.Abs(dyGoal);
                    if (score3d < bestAnyScore)
                    {
                        bestAnyScore = score3d;
                        bestAnyNode = cur;
                    }
                    if (yOk && dGoal < bestDist)
                    {
                        bestDist = dGoal;
                        bestNode = cur;
                        bestYOk = true;
                    }
                    if (yOk && ((walkOntoGoal ? (dGoal <= 0.55f) : (dGoal <= 1.25f)) || cur == gIdx))
                    {
                        bestNode = cur;
                        bestYOk = true;
                        break;
                    }
                }

                float cTvX = _gTravX[cur];
                float cTvZ = _gTravZ[cur];
                for (int d = 0; d < 4; d++)
                {
                    int nx = cx + _dx4[d];
                    int nz = cz + _dz4[d];
                    if (nx < 0 || nx >= GRID_N || nz < 0 || nz >= GRID_N) continue;
                    int nIdx = nz * GRID_N + nx;
                    if (_state[nIdx] == 2) continue;

                    if (_gWalk[nIdx] == 0)
                    {
                        Vector3 nWorld = new Vector3(
                            startPos.x + (nx - GRID_R) * CELL_SZ,
                            curY,
                            startPos.z + (nz - GRID_R) * CELL_SZ);
                        float fy;
                        Vector2 tv;
                        byte fl = StateExtractor.ProbeCellFast(nWorld, curY, lm, om, out fy, out tv);
                        bool stepOk = (Mathf.Abs(fy - curY) <= 0.65f);
                        if (!stepOk && (fl & 1) != 0 && Mathf.Abs(fy - curY) <= 0.92f)
                        {
                            // Midpoint ramp verification for steep staircases (s_wizard_3_1 / 3_2) while rejecting vertical ledges!
                            Vector3 midPt = new Vector3((curWorld.x + nWorld.x) * 0.5f, (curY + fy) * 0.5f, (curWorld.z + nWorld.z) * 0.5f);
                            float midFy;
                            stepOk = StateExtractor.TryGetFloorY(midPt, (curY + fy) * 0.5f, lm, out midFy) &&
                                     Mathf.Abs(midFy - curY) <= 0.62f && Mathf.Abs(fy - midFy) <= 0.62f;
                        }
                        bool nodeHasExact = false;
                        float dummyFy;
                        Collider dummyCol;
                        bool walk = ((fl & 1) != 0) && stepOk &&
                            !StateExtractor.IsPointOpenChasmWithFloor(new Vector3(nWorld.x, fy, nWorld.z), fy, lm, om, 0, out nodeHasExact, out dummyFy, out dummyCol);
                        // Keep A* waypoints >= 0.22m clear of open cliff edges (relative to node floor `fy` so stairs pass cleanly!)
                        if (walk)
                        {
                            if (IsOpenChasmPoint(new Vector3(nWorld.x + 0.22f, fy, nWorld.z), fy, lm, om) ||
                                IsOpenChasmPoint(new Vector3(nWorld.x - 0.22f, fy, nWorld.z), fy, lm, om) ||
                                IsOpenChasmPoint(new Vector3(nWorld.x, fy, nWorld.z + 0.22f), fy, lm, om) ||
                                IsOpenChasmPoint(new Vector3(nWorld.x, fy, nWorld.z - 0.22f), fy, lm, om))
                            {
                                walk = false;
                            }
                        }
                        // Soft-avoid partner's immediate cell
                        if (walk && (nWorld - matePos).XZ().sqrMagnitude < 0.36f && Mathf.Abs(fy - matePos.y) < 1.0f) walk = false;
                        _gWalk[nIdx] = walk ? (byte)1 : (byte)2;
                        if (walk)
                        {
                            _gSeam[nIdx] = nodeHasExact ? (byte)0 : (byte)1;
                            _gY[nIdx] = fy;
                            _gTravX[nIdx] = tv.x;
                            _gTravZ[nIdx] = tv.y;
                        }
                    }
                    if (_gWalk[nIdx] != 1) continue;
                    if (Mathf.Abs(_gY[nIdx] - curY) > 0.92f) continue;

                    float v0 = _dx4[d] * cTvX + _dz4[d] * cTvZ;
                    float v1 = _dx4[d] * _gTravX[nIdx] + _dz4[d] * _gTravZ[nIdx];
                    float minV = (v0 < v1) ? v0 : v1;
                    float maxV = (v0 > v1) ? v0 : v1;
                    float stepCost = (minV < -0.5f) ? (1.0f + 5.0f * (-minV)) : ((maxV > 0.5f) ? 0.6f : 1.0f);
                    // Pure-geometry seam penalty: crosses bridged seams cleanly perpendicular in 1 step
                    // instead of walking lengthwise along a crack above shallow water!
                    if (_gSeam[nIdx] != 0) stepCost += 3.5f;
                    float tentG = _gScore[cur] + stepCost;
                    if (tentG < _gScore[nIdx])
                    {
                        _parent[nIdx] = cur;
                        _gScore[nIdx] = tentG;
                        _fScore[nIdx] = tentG + 0.5f * (Mathf.Abs(nx - gx) + Mathf.Abs(nz - gz));
                        if (_state[nIdx] == 0)
                        {
                            _state[nIdx] = 1;
                            _openList[openCount++] = nIdx;
                        }
                    }
                }
            }

            if (!bestYOk) bestNode = bestAnyNode;

            // Reconstruct path from bestNode back to start
            int len = 0;
            int trace = bestNode;
            while (trace != -1 && trace != sIdx && len < t.Waypoints.Length)
            {
                int tx = trace % GRID_N;
                int tz = trace / GRID_N;
                t.Waypoints[len++] = new Vector3(
                    startPos.x + (tx - GRID_R) * CELL_SZ,
                    _gY[trace],
                    startPos.z + (tz - GRID_R) * CELL_SZ);
                trace = _parent[trace];
            }
            // Reverse in-place so Waypoints[0] is first step from chef
            for (int i = 0; i < len / 2; i++)
            {
                Vector3 tmp = t.Waypoints[i];
                t.Waypoints[i] = t.Waypoints[len - 1 - i];
                t.Waypoints[len - 1 - i] = tmp;
            }
            t.WaypointCount = len;
            t.WaypointIdx = 0;
            // Mark PathReachedGoal ONLY when local A* genuinely reached goal proximity on the goal's floor!
            // Greedy window-edge progress (`clippedAtWindow`) is returned separately so NavigateToward always
            // prefers the exact global reach-graph BFS over local Euclidean dead-ends.
            float totalGoalDist = (goalPos - startPos).XZ().magnitude;
            clippedAtWindow = bestYOk && (totalGoalDist > (GRID_R - 1) * CELL_SZ) && (bestDist < totalGoalDist - 1.2f);
            t.PathReachedGoal = (bestYOk && (bestDist <= (walkOntoGoal ? 1.15f : 2.25f)));
        }

        private static bool HasClearThrowLOS(Vector3 fromPos, Vector3 toPos)
        {
            int tom = StateExtractor.GetThrowObstacleMask();
            Vector3 a = new Vector3(fromPos.x, fromPos.y + 1.45f, fromPos.z);
            Vector3 b = new Vector3(toPos.x, toPos.y + 1.45f, toPos.z);
            Vector3 d = b - a;
            float dist = d.magnitude;
            if (dist < 0.9f) return true;
            // Stop 0.85m short of target center so target station/wall collider does not self-occlude LOS!
            return !Physics.Raycast(a, d / dist, dist - 0.85f, tom, QueryTriggerInteraction.Ignore);
        }

        private static Vector3 FindThrowStandPoint(Vector3 pPos, Vector3 tgtPos)
        {
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            Vector3 best = tgtPos;
            float bestCost = 1e9f;
            Vector3[] dirs = new Vector3[4] { Vector3.forward, Vector3.back, Vector3.right, Vector3.left };
            for (int di = 0; di < 4; di++)
            {
                for (int step = 2; step <= 6; step++)
                {
                    Vector3 cand = tgtPos + dirs[di] * (step * 1.15f);
                    float fy; Vector2 tv;
                    byte fl = StateExtractor.ProbeCellFast(cand, pPos.y, lm, om, out fy, out tv);
                    if ((fl & 1) != 0 && HasClearThrowLOS(cand, tgtPos))
                    {
                        float c = (cand - pPos).XZ().magnitude + 0.3f * Mathf.Abs(step - 2.5f);
                        if (c < bestCost) { bestCost = c; best = cand; }
                    }
                }
            }
            return best;
        }

    }
}
