using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Per-chef live PhysX floor flood-fill reachability, portal routing, throw stand-point search, global travelator-aware Dijkstra pathfinder fallback, and monotonic ever_reach_core tracking.
    /// </summary>
    public static partial class StateExtractor
    {
        // ===================================================================================
        // v4.5 per-chef PHYSICAL REACHABILITY (live PhysX floor flood-fill every snapshot)
        // ===================================================================================
        // Tier-1 kitchens split dynamically (rapids rafts drift apart, balloon baskets undock,
        // mine floors crack). Unity's IHandlePickup/IHandlePlacement say an object is legal
        // regardless of distance, so v4.3/v4.4 offered INTERACT/WORK on targets across the gap:
        // the executor stalled, the stall-cooldown masked them, and 60-92% of Tier-1 steps ran
        // under cooldown masks. Now INTERACT/WORK require a reachable stand cell next to the
        // target and THROW_AT requires a reachable stand cell 1.2-4.4m away.
        // v4.6 physical reachability bounds (aligned with Overcooked! 2 native physics):
        //   - REACH_INTERACT_R = 1.95f: GetFacingGridOccupant allows 1.64m docked-shuttle interaction (s_balloon_2_2) + 0.6m cell quantization (hypot(0.6,1.8)=1.90m, still < 2.4m across any 1.2m counter/chasm)
        //   - REACH_THROW_MAX  = 7.60f: real throw parabola (v=18m/s, 12 deg) lands at ~6.8m counter / ~7.4m floor (s_rapids_2_1)
        private const float REACH_CELL = 0.6f;
        private const int REACH_MAX_CELLS = 3000;
        private const float REACH_INTERACT_R = 1.95f;
        private const float REACH_THROW_MIN = 1.2f;
        private const float REACH_THROW_MAX = 7.6f;
        private static bool _reachValid = false;
        private static readonly System.Collections.Generic.Dictionary<long, float>[] _reachCells =
            new System.Collections.Generic.Dictionary<long, float>[2]
            {
                new System.Collections.Generic.Dictionary<long, float>(1024),
                new System.Collections.Generic.Dictionary<long, float>(1024),
            };
        // First portal station index in `_v4Stations` required to reach each cell (-1 = directly walkable without portals).
        private static readonly System.Collections.Generic.Dictionary<long, int>[] _reachFirstPortal =
            new System.Collections.Generic.Dictionary<long, int>[2]
            {
                new System.Collections.Generic.Dictionary<long, int>(1024),
                new System.Collections.Generic.Dictionary<long, int>(1024),
            };
        // Live travelator velocity on reachable cells (only populated on travelator tiles; empty on normal kitchens).
        private static readonly System.Collections.Generic.Dictionary<long, Vector2>[] _reachTrav =
            new System.Collections.Generic.Dictionary<long, Vector2>[2]
            {
                new System.Collections.Generic.Dictionary<long, Vector2>(64),
                new System.Collections.Generic.Dictionary<long, Vector2>(64),
            };
        private static readonly int[] _reachAlias = new int[2] { 0, 1 };
        private static readonly System.Collections.Generic.Queue<long> _reachQ = new System.Collections.Generic.Queue<long>(1024);
        private static readonly System.Collections.Generic.Dictionary<long, float> _probeCache = new System.Collections.Generic.Dictionary<long, float>(4096);
        private static readonly System.Collections.Generic.Dictionary<long, Vector2> _probeTravCache = new System.Collections.Generic.Dictionary<long, Vector2>(256);
        private static readonly System.Collections.Generic.Dictionary<long, long> _reachParent = new System.Collections.Generic.Dictionary<long, long>(1024);
        private static readonly System.Collections.Generic.Dictionary<long, float> _reachCost = new System.Collections.Generic.Dictionary<long, float>(1024);
        private static readonly System.Collections.Generic.List<long> _reachOpen = new System.Collections.Generic.List<long>(256);
        private static readonly System.Collections.Generic.List<Vector3> _reachPathTmp = new System.Collections.Generic.List<Vector3>(128);
        public static int LastReachCells0;
        public static int LastReachCells1;
        public static float LastReachMs;

        private static long ReachKey(int gx, int gz)
        {
            return (((long)(gx + 1000000)) << 32) | (uint)(gz + 1000000);
        }


        private static bool IsRampStepPassable(int gx1, int gz1, float y1, int gx2, int gz2, float y2, int lm)
        {
            float dy = Mathf.Abs(y2 - y1);
            if (dy <= 0.65f) return true;
            if (dy > 0.92f) return false;
            // Steep staircase/arch (e.g. s_wizard_3_1 / s_wizard_3_2): allow up to 0.92m ONLY if the midpoint
            // has continuous floor cleanly bridging y1 and y2 (rejects vertical 1.0m retaining walls!).
            Vector3 mid = new Vector3((gx1 + gx2) * 0.5f * REACH_CELL, (y1 + y2) * 0.5f, (gz1 + gz2) * 0.5f * REACH_CELL);
            float midY;
            return HasExactFloorPoint(mid, (y1 + y2) * 0.5f, lm, out midY) &&
                   Mathf.Abs(midY - y1) <= 0.62f && Mathf.Abs(y2 - midY) <= 0.62f;
        }

        private static bool ProbeReachCell(int gx, int gz, float refY, int lm, int om, out float floorY, out Vector2 travVel)
        {
            int yb = Mathf.RoundToInt(refY * 2f);
            long ck = ReachKey(gx, gz) ^ ((long)(yb & 0xFF) << 56);
            float cached;
            if (_probeCache.TryGetValue(ck, out cached))
            {
                floorY = cached;
                if (!_probeTravCache.TryGetValue(ck, out travVel)) travVel = Vector2.zero;
                return !float.IsNaN(cached);
            }
            Vector3 worldPt = new Vector3(gx * REACH_CELL, refY, gz * REACH_CELL);
            travVel = Vector2.zero;
            bool ok = false;
            bool hasTrav = false;
            Collider exactCol;
            if (HasExactFloorPointWithCol(worldPt, refY, lm, out floorY, out exactCol))
            {
                // Fast exact-floor path (~95% of walkable cells): 1 Raycast + 1 OverlapSphere (skips SphereCast + duplicate raycast!)
                if (!HasHazardTriggerAt(new Vector3(worldPt.x, floorY + 0.30f, worldPt.z), 0.25f) &&
                    !HasReachTorsoObstacle(worldPt.x, floorY, worldPt.z, exactCol, om))
                {
                    ok = true;
                    if (_sceneHasTravelators && exactCol != null)
                    {
                        IMovingSurface dummySurf;
                        travVel = EvalTravelatorOnCol(exactCol, worldPt, floorY, null, null, out dummySurf);
                        hasTrav = (travVel.x * travVel.x + travVel.y * travVel.y > 0.01f);
                    }
                }
            }
            else
            {
                // Narrow bridged-seam fallback (docked rafts/platforms where exact center misses by <=0.24m)
                byte fl = ProbeCellFast(worldPt, refY, lm, om, out floorY, out travVel);
                if ((fl & 1) != 0)
                {
                    Vector3 floorPt = new Vector3(worldPt.x, floorY, worldPt.z);
                    if (!HasHazardTriggerAt(new Vector3(worldPt.x, floorY + 0.30f, worldPt.z), 0.25f) &&
                        IsBridgedNarrowSeam(floorPt, floorY, lm))
                    {
                        ok = true;
                        hasTrav = ((fl & 16) != 0);
                    }
                }
            }
            _probeCache[ck] = ok ? floorY : float.NaN;
            if (ok && hasTrav) _probeTravCache[ck] = travVel;
            return ok;
        }

        private static void ReachFlood(System.Collections.Generic.Dictionary<long, float> cells,
            System.Collections.Generic.Dictionary<long, int> firstPortals,
            System.Collections.Generic.Dictionary<long, Vector2> travMap,
            Vector3 seed, int firstPortalIdx, int lm, int om)
        {
            float snappedY;
            float seedY = TrySnapToFloor(seed, lm, out snappedY) ? snappedY : seed.y;
            int sx = Mathf.RoundToInt(seed.x / REACH_CELL);
            int sz = Mathf.RoundToInt(seed.z / REACH_CELL);
            long sk = ReachKey(sx, sz);
            if (cells.ContainsKey(sk)) return;
            cells[sk] = seedY;  // seed cell is always "reachable" (chef or portal exit stands above it)
            firstPortals[sk] = firstPortalIdx;
            float sFy; Vector2 sTv;
            if (ProbeReachCell(sx, sz, seedY, lm, om, out sFy, out sTv) && (sTv.x * sTv.x + sTv.y * sTv.y > 0.01f))
                travMap[sk] = sTv;
            _reachQ.Clear();
            _reachQ.Enqueue(sk);
            while (_reachQ.Count > 0 && cells.Count < REACH_MAX_CELLS)
            {
                long k = _reachQ.Dequeue();
                int gx = (int)((k >> 32) - 1000000);
                int gz = (int)((k & 0xFFFFFFFFL) - 1000000);
                float cy = cells[k];
                for (int d = 0; d < 4; d++)
                {
                    int nx = gx + (d == 0 ? 1 : (d == 1 ? -1 : 0));
                    int nz = gz + (d == 2 ? 1 : (d == 3 ? -1 : 0));
                    long nk = ReachKey(nx, nz);
                    if (cells.ContainsKey(nk)) continue;
                    float fy; Vector2 tv;
                    if (!ProbeReachCell(nx, nz, cy, lm, om, out fy, out tv)) continue;
                    if (!IsRampStepPassable(gx, gz, cy, nx, nz, fy, lm)) continue;
                    cells[nk] = fy;
                    firstPortals[nk] = firstPortalIdx;
                    if (tv.x * tv.x + tv.y * tv.y > 0.01f) travMap[nk] = tv;
                    _reachQ.Enqueue(nk);
                }
            }
        }

        /// <summary>
        /// Pure-geometry diagonal corner-pinch check: a chef standing diagonally (`|dx|>0.65 && |dz|>0.65`)
        /// behind TWO touching solid counters/walls at `(goal.x, stand.z)` and `(stand.x, goal.z)` cannot
        /// reach through the sealed corner seam in Overcooked! 2 (e.g. 4-side-enclosed `+` conveyor junctions
        /// and corner rubbish bins in s_city_h8). Zero PhysX cost for any cardinally-adjacent stand cell.
        /// </summary>
        private static bool IsDiagonalCornerPinched(Vector3 standPos, Vector3 goalPos, int obstacleMask)
        {
            float adx = Mathf.Abs(goalPos.x - standPos.x);
            float adz = Mathf.Abs(goalPos.z - standPos.z);
            if (adx <= 0.65f || adz <= 0.65f) return false;
            float baseY = standPos.y;
            return HasSolidObstacleAt(new Vector3(goalPos.x, baseY, standPos.z), baseY, obstacleMask) &&
                   HasSolidObstacleAt(new Vector3(standPos.x, baseY, goalPos.z), baseY, obstacleMask);
        }

        private static bool CellsNearSigned(System.Collections.Generic.Dictionary<long, float> cells,
            System.Collections.Generic.Dictionary<long, int> firstPortals, bool directOnly,
            Vector3 p, float rMin, float rMax, float minDy, float maxDy, out long bestKey, bool checkChasm = false)
        {
            bestKey = -1L;
            int r = Mathf.CeilToInt(rMax / REACH_CELL);
            float rMin2 = rMin * rMin, rMax2 = rMax * rMax;
            int boxArea = (2 * r + 1) * (2 * r + 1);
            float bestD2 = 1e9f;
            int lm = 0, om = 0;
            if (checkChasm) GetPhysicsMasks(out lm, out om);
            if (boxArea > cells.Count)
            {
                foreach (var kv in cells)
                {
                    float dy = p.y - kv.Value;
                    if (dy < minDy || dy > maxDy) continue;
                    if (directOnly)
                    {
                        int fp;
                        if (firstPortals != null && firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                    }
                    int cgx = (int)((kv.Key >> 32) - 1000000);
                    int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                    float cx = cgx * REACH_CELL;
                    float cz = cgz * REACH_CELL;
                    float ex = cx - p.x;
                    float ez = cz - p.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 >= rMin2 && d2 <= rMax2 && d2 < bestD2)
                    {
                        Vector3 cPos = new Vector3(cx, kv.Value, cz);
                        if (checkChasm && (IsDiagonalCornerPinched(cPos, p, om) || (d2 > 0.9025f && IsGoalAcrossOpenChasm(cPos, p, lm, om))))
                            continue;
                        bestD2 = d2;
                        bestKey = kv.Key;
                    }
                }
                return bestKey != -1L;
            }
            int gx = Mathf.RoundToInt(p.x / REACH_CELL);
            int gz = Mathf.RoundToInt(p.z / REACH_CELL);
            for (int dx = -r; dx <= r; dx++)
            {
                for (int dz = -r; dz <= r; dz++)
                {
                    long k = ReachKey(gx + dx, gz + dz);
                    float fy;
                    if (!cells.TryGetValue(k, out fy)) continue;
                    float dy = p.y - fy;
                    if (dy < minDy || dy > maxDy) continue;
                    if (directOnly)
                    {
                        int fp;
                        if (firstPortals != null && firstPortals.TryGetValue(k, out fp) && fp != -1) continue;
                    }
                    float cx = (gx + dx) * REACH_CELL;
                    float cz = (gz + dz) * REACH_CELL;
                    float ex = cx - p.x;
                    float ez = cz - p.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 >= rMin2 && d2 <= rMax2 && d2 < bestD2)
                    {
                        Vector3 cPos = new Vector3(cx, fy, cz);
                        if (checkChasm && (IsDiagonalCornerPinched(cPos, p, om) || (d2 > 0.9025f && IsGoalAcrossOpenChasm(cPos, p, lm, om))))
                            continue;
                        bestD2 = d2;
                        bestKey = k;
                    }
                }
            }
            return bestKey != -1L;
        }

        private static bool HasClearPortalEntryFromCell(long cellKey, float cellY, Vector3 entry, int om)
        {
            int cgx = (int)((cellKey >> 32) - 1000000);
            int cgz = (int)((cellKey & 0xFFFFFFFFL) - 1000000);
            Vector3 cPos = new Vector3(cgx * REACH_CELL, cellY, cgz * REACH_CELL);
            Vector3 d = entry - cPos;
            d.y = 0f;
            float dist = d.magnitude;
            if (dist <= 0.35f) return true;
            // DistanceToSolidBarrier ignores Teleportal colliders (role bit 4) while blocking on real solid walls,
            // preventing wall-mounted exit-only portals (e.g. s_wizard_school_3_4 lower exit) from being marked walk-in!
            float wall = DistanceToSolidBarrier(cPos, d / dist, dist, cellY, om);
            return wall >= dist - 0.30f;
        }

        private static bool FindWalkablePortalEntryCell(System.Collections.Generic.Dictionary<long, float> cells,
            System.Collections.Generic.Dictionary<long, int> firstPortals, bool directOnly,
            Vector3 entry, int om, out long bestKey)
        {
            bestKey = -1L;
            const float rMax = 1.35f;
            const float rMax2 = rMax * rMax;
            const float minDy = -0.45f;
            const float maxDy = 1.45f;
            int r = Mathf.CeilToInt(rMax / REACH_CELL);
            int gx = Mathf.RoundToInt(entry.x / REACH_CELL);
            int gz = Mathf.RoundToInt(entry.z / REACH_CELL);
            float bestD2 = 1e9f;
            for (int dx = -r; dx <= r; dx++)
            {
                for (int dz = -r; dz <= r; dz++)
                {
                    long k = ReachKey(gx + dx, gz + dz);
                    float fy;
                    if (!cells.TryGetValue(k, out fy)) continue;
                    float dy = entry.y - fy;
                    if (dy < minDy || dy > maxDy) continue;
                    if (directOnly)
                    {
                        int fp;
                        if (firstPortals != null && firstPortals.TryGetValue(k, out fp) && fp != -1) continue;
                    }
                    float ex = (gx + dx) * REACH_CELL - entry.x;
                    float ez = (gz + dz) * REACH_CELL - entry.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 <= rMax2 && d2 < bestD2 && HasClearPortalEntryFromCell(k, fy, entry, om))
                    {
                        bestD2 = d2;
                        bestKey = k;
                    }
                }
            }
            return bestKey != -1L;
        }

        /// <summary>Flood-fill the walkable floor reachable by each chef (shared probe cache, floor-snapped player portals tracked).</summary>
        private static void ComputeReachability()
        {
            _reachValid = false;
            if (_players == null || _players.Length < 1) return;
            int lm, om;
            GetPhysicsMasks(out lm, out om);
            _probeCache.Clear();
            _probeTravCache.Clear();
            for (int ci = 0; ci < 2; ci++)
            {
                _reachCells[ci].Clear();
                _reachFirstPortal[ci].Clear();
                _reachTrav[ci].Clear();
                _reachAlias[ci] = ci;
                if (ci >= _players.Length || _players[ci] == null) continue;
                Vector3 pp = _players[ci].transform.position;
                long pKey = ReachKey(Mathf.RoundToInt(pp.x / REACH_CELL), Mathf.RoundToInt(pp.z / REACH_CELL));
                int fp0;
                if (ci == 1 && _reachCells[0].Count > 0 &&
                    _reachFirstPortal[0].TryGetValue(pKey, out fp0) && fp0 == -1)
                {
                    float fy0 = _reachCells[0][pKey];
                    if (Mathf.Abs(pp.y - fy0) <= 1.2f)
                    {
                        _reachAlias[1] = 0;  // same directly-walkable floor region: share flood fill & portal table
                        continue;
                    }
                }
                System.Collections.Generic.Dictionary<long, float> cells = _reachCells[ci];
                System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[ci];
                System.Collections.Generic.Dictionary<long, Vector2> travMap = _reachTrav[ci];
                ReachFlood(cells, firstPortals, travMap, pp, -1, lm, om);
                // Follow player teleportals (TeleportalPlayerSender) up to 4 hops, snapping exitPos to real floor!
                for (int hop = 0; hop < 4; hop++)
                {
                    bool grew = false;
                    for (int i = 0; i < _v4Stations.Count; i++)
                    {
                        CachedStationInfo st = _v4Stations[i];
                        if (st.Portal == null || !st.AcceptsPlayer || st.Portal.m_exitPortal == null || st.Go == null || !st.Go.activeInHierarchy) continue;
                        Vector3 entry = st.Portal.m_teleportPoint != null ? st.Portal.m_teleportPoint.position : st.Go.transform.position;
                        long nearKey;
                        if (!FindWalkablePortalEntryCell(cells, firstPortals, false, entry, om, out nearKey)) continue;
                        int nearFp = -1;
                        firstPortals.TryGetValue(nearKey, out nearFp);
                        int hopFirstPortal = (nearFp == -1) ? i : nearFp;
                        Teleportal exitTp = st.Portal.m_exitPortal.GetComponent<Teleportal>();
                        Vector3 exitPos = (exitTp != null && exitTp.m_teleportPoint != null) ? exitTp.m_teleportPoint.position : st.Portal.m_exitPortal.transform.position;
                        float snappedExitY;
                        if (TrySnapToFloor(exitPos, lm, out snappedExitY)) exitPos.y = snappedExitY;
                        long ek = ReachKey(Mathf.RoundToInt(exitPos.x / REACH_CELL), Mathf.RoundToInt(exitPos.z / REACH_CELL));
                        if (cells.ContainsKey(ek)) continue;
                        ReachFlood(cells, firstPortals, travMap, exitPos, hopFirstPortal, lm, om);
                        grew = true;
                    }
                    if (!grew) break;
                }
            }
            LastReachCells0 = _reachCells[_reachAlias[0]].Count;
            LastReachCells1 = _reachCells[_reachAlias[1]].Count;
            _reachValid = true;
        }

        public static bool HasTravelatorsFor(int ci)
        {
            if (ci < 0 || ci > 1) return false;
            return _reachTrav[_reachAlias[ci]].Count > 0;
        }

        /// <summary>Chef `ci` can walk cleanly into player portal `entry` (1.35m unobstructed doorway, single source of truth with ReachFlood & StepChef).</summary>
        public static bool IsPlayerPortalReachableFor(int ci, Vector3 entry, bool directOnly = false)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            if (cells.Count == 0) return true;
            int lm, om;
            GetPhysicsMasks(out lm, out om);
            long dummy;
            return FindWalkablePortalEntryCell(cells, _reachFirstPortal[al], directOnly, entry, om, out dummy);
        }

        /// <summary>
        /// Fast 2-pass exact reachability existence check (100% equivalent to CellsNearSigned(..., out dummy, checkChasm)):
        /// Pass 1 checks the immediate <=0.95m neighborhood with ZERO PhysX raycasts (~95% hit rate on adjacent stations);
        /// Pass 2 scans (0.95m, rMax] and returns true immediately on the FIRST cell not separated by an open chasm.
        /// </summary>
        private static bool HasReachableCellNear(System.Collections.Generic.Dictionary<long, float> cells,
            System.Collections.Generic.Dictionary<long, int> firstPortals, bool directOnly,
            Vector3 p, float rMax, float minDy, float maxDy, bool checkChasm = true)
        {
            if (cells == null || cells.Count == 0) return false;
            float rMax2 = rMax * rMax;
            const float innerMax2 = 0.9025f; // 0.95m (IsGoalAcrossOpenChasm returns false below 0.95m)
            int gx = Mathf.RoundToInt(p.x / REACH_CELL);
            int gz = Mathf.RoundToInt(p.z / REACH_CELL);
            const int rIn = 2;
            for (int dx = -rIn; dx <= rIn; dx++)
            {
                for (int dz = -rIn; dz <= rIn; dz++)
                {
                    long k = ReachKey(gx + dx, gz + dz);
                    float fy;
                    if (!cells.TryGetValue(k, out fy)) continue;
                    float dy = p.y - fy;
                    if (dy < minDy || dy > maxDy) continue;
                    if (directOnly)
                    {
                        int fp;
                        if (firstPortals != null && firstPortals.TryGetValue(k, out fp) && fp != -1) continue;
                    }
                    float ex = (gx + dx) * REACH_CELL - p.x;
                    float ez = (gz + dz) * REACH_CELL - p.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 <= innerMax2 && d2 <= rMax2) return true;
                }
            }
            if (rMax2 <= innerMax2) return false;
            int lm = 0, om = 0;
            if (checkChasm) GetPhysicsMasks(out lm, out om);
            int r = Mathf.CeilToInt(rMax / REACH_CELL);
            for (int dx = -r; dx <= r; dx++)
            {
                for (int dz = -r; dz <= r; dz++)
                {
                    long k = ReachKey(gx + dx, gz + dz);
                    float fy;
                    if (!cells.TryGetValue(k, out fy)) continue;
                    float dy = p.y - fy;
                    if (dy < minDy || dy > maxDy) continue;
                    if (directOnly)
                    {
                        int fp;
                        if (firstPortals != null && firstPortals.TryGetValue(k, out fp) && fp != -1) continue;
                    }
                    float cx = (gx + dx) * REACH_CELL;
                    float cz = (gz + dz) * REACH_CELL;
                    float ex = cx - p.x;
                    float ez = cz - p.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 > innerMax2 && d2 <= rMax2)
                    {
                        Vector3 cPos = new Vector3(cx, fy, cz);
                        if (!checkChasm || (!IsDiagonalCornerPinched(cPos, p, om) && !IsGoalAcrossOpenChasm(cPos, p, lm, om)))
                            return true;
                    }
                }
            }
            return false;
        }

        private static bool HasReachableCellInRing(System.Collections.Generic.Dictionary<long, float> cells,
            System.Collections.Generic.Dictionary<long, int> firstPortals, bool directOnly,
            Vector3 p, float rMin, float rMax, float minDy, float maxDy)
        {
            if (cells == null || cells.Count == 0) return false;
            float rMin2 = rMin * rMin, rMax2 = rMax * rMax;
            foreach (var kv in cells)
            {
                float dy = p.y - kv.Value;
                if (dy < minDy || dy > maxDy) continue;
                if (directOnly)
                {
                    int fp;
                    if (firstPortals != null && firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                }
                int cgx = (int)((kv.Key >> 32) - 1000000);
                int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                float ex = cgx * REACH_CELL - p.x;
                float ez = cgz * REACH_CELL - p.z;
                float d2 = ex * ex + ez * ez;
                if (d2 >= rMin2 && d2 <= rMax2) return true;
            }
            return false;
        }

        /// <summary>Chef `ci` can stand next to `p` (INTERACT / WORK range, portal hops allowed when directOnly=false; rejects open chasms for ActionMasks/Executor parity).</summary>
        public static bool IsReachableFor(int ci, Vector3 p, bool directOnly = false, float minDy = -0.55f, float maxDy = 0.82f)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            if (cells.Count == 0) return true;
            return HasReachableCellNear(cells, _reachFirstPortal[al], directOnly, p, REACH_INTERACT_R, minDy, maxDy, true);
        }

        /// <summary>
        /// Pure-geometry reachability for an item lying directly on the floor (`hostKind == "floor"`).
        /// Unlike station centers (which sit 0.60m inside solid counters), a floor item cannot be picked up
        /// through a solid counter/wall from the opposite side (e.g. s_balloon_6_4 wedged behind central counters).
        /// Requires a reachable floor cell within 1.35m (|dy| <= 0.65m), no open chasm, and no solid barrier
        /// blocking line-of-sight between the standing cell and the floor item.
        /// </summary>
        public static bool IsFloorItemReachableFor(int ci, Vector3 p)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            if (cells.Count == 0) return true;
            int lm, om;
            GetPhysicsMasks(out lm, out om);
            const float rMax = 1.35f;
            const float rMax2 = rMax * rMax;
            int r = Mathf.CeilToInt(rMax / REACH_CELL);
            int gx = Mathf.RoundToInt(p.x / REACH_CELL);
            int gz = Mathf.RoundToInt(p.z / REACH_CELL);
            for (int dx = -r; dx <= r; dx++)
            {
                for (int dz = -r; dz <= r; dz++)
                {
                    long k = ReachKey(gx + dx, gz + dz);
                    float fy;
                    if (!cells.TryGetValue(k, out fy)) continue;
                    float dy = p.y - fy;
                    if (dy < -0.55f || dy > 0.65f) continue;
                    float cx = (gx + dx) * REACH_CELL;
                    float cz = (gz + dz) * REACH_CELL;
                    float vx = p.x - cx;
                    float vz = p.z - cz;
                    float d2 = vx * vx + vz * vz;
                    if (d2 > rMax2) continue;
                    Vector3 cPos = new Vector3(cx, fy, cz);
                    if (d2 > 0.04f)
                    {
                        if (IsGoalAcrossOpenChasm(cPos, p, lm, om)) continue;
                        float dist = Mathf.Sqrt(d2);
                        Vector3 dir = new Vector3(vx / dist, 0f, vz / dist);
                        float wall = DistanceToSolidBarrier(cPos, dir, dist, fy, om);
                        if (wall < dist - 0.18f) continue;
                    }
                    return true;
                }
            }
            return false;
        }

        /// <summary>If `goalPos` is reachable for chef `ci` ONLY via a player portal, returns the first portal's entry GameObject and teleport point.</summary>
        public static bool TryGetPortalToGoal(int ci, Vector3 goalPos, bool isPortalGoal, out GameObject portalGo, out Vector3 portalEntryPos)
        {
            portalGo = null;
            portalEntryPos = goalPos;
            if (ci < 0 || ci > 1) return false;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[al];
            if (cells.Count == 0) return false;
            float minDy = isPortalGoal ? -0.45f : -0.55f;
            float maxDy = isPortalGoal ? 1.45f : 0.82f;
            long directKey;
            if (CellsNearSigned(cells, firstPortals, true, goalPos, 0f, REACH_INTERACT_R, minDy, maxDy, out directKey))
                return false;  // Directly reachable on current floor without any portal!
            long portalKey;
            if (!CellsNearSigned(cells, firstPortals, false, goalPos, 0f, REACH_INTERACT_R, minDy, maxDy, out portalKey))
                return false;
            int pIdx;
            if (!firstPortals.TryGetValue(portalKey, out pIdx) || pIdx < 0 || pIdx >= _v4Stations.Count)
                return false;
            CachedStationInfo pst = _v4Stations[pIdx];
            if (pst.Go == null || pst.Portal == null || !pst.Go.activeInHierarchy) return false;
            portalGo = pst.Go;
            portalEntryPos = (pst.Portal.m_teleportPoint != null) ? pst.Portal.m_teleportPoint.position : pst.Go.transform.position;
            return true;
        }

        private static bool HasReachCellNear(System.Collections.Generic.Dictionary<long, float> cells,
            float wx, float wz, float refY, float minDy, float maxDy, float radius = 0.65f)
        {
            if (cells == null || cells.Count == 0) return false;
            int gx = Mathf.RoundToInt(wx / REACH_CELL);
            int gz = Mathf.RoundToInt(wz / REACH_CELL);
            int r = Mathf.CeilToInt(radius / REACH_CELL);
            float r2 = radius * radius;
            for (int dx = -r; dx <= r; dx++)
            {
                for (int dz = -r; dz <= r; dz++)
                {
                    float fy;
                    if (!cells.TryGetValue(ReachKey(gx + dx, gz + dz), out fy)) continue;
                    float dy = fy - refY;
                    if (dy < minDy || dy > maxDy) continue;
                    float ex = (gx + dx) * REACH_CELL - wx;
                    float ez = (gz + dz) * REACH_CELL - wz;
                    if (ex * ex + ez * ez <= r2) return true;
                }
            }
            return false;
        }

        private static bool HasAnyReachCellNear(float wx, float wz, float refY, float minDy, float maxDy, float radius = 0.85f)
        {
            if (HasReachCellNear(_reachCells[0], wx, wz, refY, minDy, maxDy, radius)) return true;
            if (_reachAlias[1] != 0 && HasReachCellNear(_reachCells[1], wx, wz, refY, minDy, maxDy, radius)) return true;
            return false;
        }

        private static bool HasNearAttachStationOnRay(Vector3 fromPos, float ux, float uz)
        {
            // An empty low AttachStation directly in front of the thrower (0.45-2.35m, e.g. corner chopping board)
            // physically intercepts a cross-island launch before it leaves the near bank!
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null || st.AttachStation == null) continue;
                if (st.Kind == "serving" || st.Kind == "bin") continue;
                if (st.AttachStation.HasItem()) continue;
                Vector3 sp = st.Go.transform.position;
                if (Mathf.Abs(sp.y - fromPos.y) > 0.75f) continue;
                float rx = sp.x - fromPos.x;
                float rz = sp.z - fromPos.z;
                float along = rx * ux + rz * uz;
                if (along < 0.45f || along > 2.35f) continue;
                float perp = Mathf.Abs(rx * (-uz) + rz * ux);
                if (perp <= 0.58f) return true;
            }
            return false;
        }

        private static bool IsCrossIslandBallisticLandingValid(int ci, Vector3 fromPos, Vector3 tgtPos, float minDy, float maxDy, int tom, bool fromGridCell = false)
        {
            if (ci < 0 || ci > 1 || _reachAlias[1] == 0) return false;
            System.Collections.Generic.Dictionary<long, float> mateCells = _reachCells[_reachAlias[1 - ci]];
            if (mateCells.Count == 0) return false;
            float dx = tgtPos.x - fromPos.x;
            float dz = tgtPos.z - fromPos.z;
            float dist = Mathf.Sqrt(dx * dx + dz * dz);
            if (dist <= 6.6f) return false;
            float invD = 1f / dist;
            float ux = dx * invD;
            float uz = dz * invD;
            if (HasNearAttachStationOnRay(fromPos, ux, uz)) return false;

            // Real Overcooked! 2 fixed-velocity throw arc (18 m/s, 12 deg) touches down on flat floor at ~6.95-7.35m.
            // Quantized `_reachCells` centers can sit up to ~0.55m inboard from the physical rail (`x=7.2` vs `7.46`),
            // so grid-cell reachability tests the rail-shifted touchdown (`7.35m`, r=0.80m), while live SkillExecutor
            // release (`fromGridCell=false`) requires BOTH ends of `[6.95, 7.30]m` on mate's floor so items never clip!
            if (fromGridCell)
            {
                if (!HasReachCellNear(mateCells, fromPos.x + ux * 7.35f, fromPos.z + uz * 7.35f, fromPos.y, minDy, maxDy, 0.80f))
                    return false;
            }
            else
            {
                if (!HasReachCellNear(mateCells, fromPos.x + ux * 6.95f, fromPos.z + uz * 6.95f, fromPos.y, minDy, maxDy, 0.65f))
                    return false;
                if (!HasReachCellNear(mateCells, fromPos.x + ux * 7.30f, fromPos.z + uz * 7.30f, fromPos.y, minDy, maxDy, 0.65f))
                    return false;
            }

            Vector3 a = new Vector3(fromPos.x, fromPos.y + 1.45f, fromPos.z);
            Vector3 d3 = new Vector3(ux, 0f, uz);
            if (Physics.Raycast(a, d3, 6.60f, tom, QueryTriggerInteraction.Ignore))
                return false;
            // Also verify the descending mid-height leg (3.5-6.5m at y+0.78m, r=0.24m ingredient radius) against
            // Unity's exact thrown-item collision mask `tom` (catches narrow corner posts / balloon rims!).
            Vector3 descStart = new Vector3(fromPos.x + ux * 3.50f, fromPos.y + 0.78f, fromPos.z + uz * 3.50f);
            if (Physics.SphereCastNonAlloc(descStart, 0.24f, d3, _rayHits, 3.00f, tom, QueryTriggerInteraction.Ignore) > 0)
                return false;
            return true;
        }

        /// <summary>
        /// Pure-physics counter throw landing guard: Overcooked! 2's fixed-velocity throw rises to y~1.0-1.2m at
        /// 1.6-5.5m and sails OVER low plain counters into the zone 6.5-7.2m away. A counter throw from `fromPos`
        /// is physically safe only if the ballistic overshoot lands on walkable kitchen floor OR stops against a
        /// solid back wall within 2.1m behind the counter (prevents throwing over floating shuttle counters into voids).
        /// </summary>
        public static bool IsCounterThrowSafeAt(int ci, Vector3 fromPos, Vector3 tgtPos)
        {
            float dx = tgtPos.x - fromPos.x;
            float dz = tgtPos.z - fromPos.z;
            float dist = Mathf.Sqrt(dx * dx + dz * dz);
            if (dist < 1.1f) return false;
            float invD = 1f / dist;
            float ux = dx * invD;
            float uz = dz * invD;
            if (HasAnyReachCellNear(fromPos.x + ux * 7.00f, fromPos.z + uz * 7.00f, fromPos.y, -0.75f, 1.05f, 0.90f))
                return true;
            if (HasAnyReachCellNear(fromPos.x + ux * 6.45f, fromPos.z + uz * 6.45f, fromPos.y, -0.75f, 1.05f, 0.90f))
                return true;
            int lm, om;
            GetPhysicsMasks(out lm, out om);
            float backWall = DistanceToSolidBarrier(tgtPos, new Vector3(ux, 0f, uz), 2.2f, tgtPos.y, om);
            return backWall <= 2.1f;
        }

        /// <summary>Chef `ci` can reach a directly-walkable stand cell 1.2-7.6m from `p` (THROW_AT range).</summary>
        public static bool IsThrowReachableFor(int ci, Vector3 p, float minDy = -0.55f, float maxDy = 1.35f)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            if (cells.Count == 0) return true;
            return HasReachableCellInRing(cells, _reachFirstPortal[al], true, p, REACH_THROW_MIN, REACH_THROW_MAX, minDy, maxDy);
        }

        /// <summary>
        /// Pure-physics cross-island ballistic throw reachability (`_reachAlias[1] != 0`): true if chef `ci` has a
        /// bank cell from which throwing toward target `p` (up to `maxTargetDist`, e.g. cross-island front counters
        /// at 8.1m or teammate across the island at 10-16m) touches down cleanly on teammate's reachable floor!
        /// </summary>
        public static bool IsCrossIslandThrowReachableFor(int ci, Vector3 p, float maxTargetDist, float minDy = -0.55f, float maxDy = 1.35f)
        {
            if (!_reachValid || ci < 0 || ci > 1 || _reachAlias[1] == 0) return false;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[al];
            if (cells.Count == 0) return false;
            int tom = GetThrowObstacleMask();
            float minD2 = 6.6f * 6.6f;
            float maxD2 = maxTargetDist * maxTargetDist;
            foreach (var kv in cells)
            {
                int fp;
                if (firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                float fy = kv.Value;
                float dy = p.y - fy;
                if (dy < minDy || dy > maxDy) continue;
                int cgx = (int)((kv.Key >> 32) - 1000000);
                int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                float cx = cgx * REACH_CELL;
                float cz = cgz * REACH_CELL;
                float ex = p.x - cx;
                float ez = p.z - cz;
                float d2 = ex * ex + ez * ez;
                if (d2 <= minD2 || d2 > maxD2) continue;
                if (IsCrossIslandBallisticLandingValid(ci, new Vector3(cx, fy, cz), p, minDy, maxDy, tom, true))
                    return true;
            }
            return false;
        }

        /// <summary>
        /// Safe throw reachability for plain `counter` stations: combines overshoot-safe normal range (1.2-7.6m)
        /// with cross-island front-row bank touchdown (6.6-10.5m).
        /// </summary>
        public static bool IsCounterThrowReachableFor(int ci, Vector3 p, float minDy = -0.55f, float maxDy = 1.35f)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[al];
            if (cells.Count == 0) return true;
            bool sep = (_reachAlias[1] != 0);
            int tom = sep ? GetThrowObstacleMask() : 0;
            float rMin2 = REACH_THROW_MIN * REACH_THROW_MIN;
            float rMax2 = REACH_THROW_MAX * REACH_THROW_MAX;
            float crossMax2 = 10.5f * 10.5f;
            foreach (var kv in cells)
            {
                int fp;
                if (firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                float fy = kv.Value;
                float dy = p.y - fy;
                if (dy < minDy || dy > maxDy) continue;
                int cgx = (int)((kv.Key >> 32) - 1000000);
                int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                float cx = cgx * REACH_CELL;
                float cz = cgz * REACH_CELL;
                float ex = p.x - cx;
                float ez = p.z - cz;
                float d2 = ex * ex + ez * ez;
                if (d2 >= rMin2 && d2 <= rMax2)
                {
                    if (IsCounterThrowSafeAt(ci, new Vector3(cx, fy, cz), p))
                        return true;
                }
                else if (sep && d2 > rMax2 && d2 <= crossMax2)
                {
                    if (IsCrossIslandBallisticLandingValid(ci, new Vector3(cx, fy, cz), p, minDy, maxDy, tom, true))
                        return true;
                }
            }
            return false;
        }

        /// <summary>Live SkillExecutor check: is chef `ci` currently at a valid cross-island bank release point?</summary>
        public static bool IsLiveCrossIslandThrowReady(int ci, Vector3 chefPos, Vector3 tgtPos)
        {
            if (ci < 0 || ci > 1 || _reachAlias[1] == 0) return false;
            int tom = GetThrowObstacleMask();
            return IsCrossIslandBallisticLandingValid(ci, chefPos, tgtPos, -0.55f, 1.35f, tom);
        }

        /// <summary>
        /// Best throw stand point for chef `ci` among its directly-walkable reachable cells (last snapshot):
        /// supports both direct catch range (1.3-7.6m, with overshoot safety for plain counters) and
        /// cross-island ballistic bank touchdown (up to 18.0m for teammates / 10.5m for cross-island stations).
        /// Used by SkillExecutor THROW_AT navigation.
        /// </summary>
        private static readonly System.Collections.Generic.List<KeyValuePairF> _throwCands =
            new System.Collections.Generic.List<KeyValuePairF>(64);
        private static readonly System.Collections.Generic.List<KeyValuePairF> _throwCrossCands =
            new System.Collections.Generic.List<KeyValuePairF>(32);
        private static readonly Comparison<KeyValuePairF> _cmpKeyValuePairF =
            delegate (KeyValuePairF a, KeyValuePairF b) { return a.Cost.CompareTo(b.Cost); };

        public static bool TryFindThrowStand(int ci, Vector3 chefPos, Vector3 tgt, out Vector3 stand, bool targetIsCounter = false)
        {
            stand = tgt;
            if (ci < 0 || ci > 1) return false;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[al];
            System.Collections.Generic.Dictionary<long, Vector2> travMap = _reachTrav[al];
            if (cells.Count == 0) return false;
            int tom = GetThrowObstacleMask();
            bool sep = (_reachAlias[1] != 0);
            float maxCrossDist = targetIsCounter ? 10.5f : 18.0f;
            float maxCrossDist2 = maxCrossDist * maxCrossDist;
            float rMin2 = 1.3f * 1.3f;
            float rMax2 = REACH_THROW_MAX * REACH_THROW_MAX;
            bool hasTrav = travMap.Count > 0;
            _throwCands.Clear();
            _throwCrossCands.Clear();
            foreach (var kv in cells)
            {
                int fp;
                if (firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                float fy = kv.Value;
                float dy = tgt.y - fy;
                if (dy < -0.55f || dy > 1.35f) continue;
                int cgx = (int)((kv.Key >> 32) - 1000000);
                int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                float cx = cgx * REACH_CELL;
                float cz = cgz * REACH_CELL;
                float dtx = cx - tgt.x;
                float dtz = cz - tgt.z;
                float dT2 = dtx * dtx + dtz * dtz;
                if (dT2 < rMin2 || dT2 > (sep ? maxCrossDist2 : rMax2)) continue;
                Vector3 c = new Vector3(cx, fy, cz);
                if (dT2 <= rMax2)
                {
                    if (targetIsCounter && !IsCounterThrowSafeAt(ci, c, tgt)) continue;
                    float dT = Mathf.Sqrt(dT2);
                    float dcx = cx - chefPos.x;
                    float dcz = cz - chefPos.z;
                    float dChef = Mathf.Sqrt(dcx * dcx + dcz * dcz);
                    float travPen = (hasTrav && travMap.ContainsKey(kv.Key)) ? 4.5f : 0f;
                    // Prefer reliable landing distance (<=5.8m) and solid ground over fast travelators!
                    float rangePen = (dT > 5.8f) ? (1.0f + 1.8f * (dT - 5.8f)) : (0.25f * Mathf.Abs(dT - 3.0f));
                    float cost = 0.55f * dChef + rangePen + travPen;
                    _throwCands.Add(new KeyValuePairF(cost, c));
                }
                else if (sep && dT2 > 6.6f * 6.6f)
                {
                    if (IsCrossIslandBallisticLandingValid(ci, c, tgt, -0.55f, 1.35f, tom, true))
                    {
                        float dT = Mathf.Sqrt(dT2);
                        float dcx = cx - chefPos.x;
                        float dcz = cz - chefPos.z;
                        float dChef = Mathf.Sqrt(dcx * dcx + dcz * dcz);
                        float travPen = (hasTrav && travMap.ContainsKey(kv.Key)) ? 4.5f : 0f;
                        float cost = 0.65f * dChef + 0.35f * dT + travPen;
                        _throwCrossCands.Add(new KeyValuePairF(cost, c));
                    }
                }
            }
            if (_throwCands.Count > 0)
            {
                _throwCands.Sort(_cmpKeyValuePairF);
                int nCheck = Mathf.Min(_throwCands.Count, 12);
                for (int i = 0; i < nCheck; i++)
                {
                    Vector3 c = _throwCands[i].Pos;
                    Vector3 a = new Vector3(c.x, c.y + 1.45f, c.z);
                    Vector3 b = new Vector3(tgt.x, tgt.y + 1.45f, tgt.z);
                    Vector3 dvec = b - a;
                    float dist = dvec.magnitude;
                    if (dist < 0.9f || !Physics.Raycast(a, dvec / dist, Mathf.Max(dist - 0.85f, 0.01f), tom, QueryTriggerInteraction.Ignore))
                    {
                        stand = c;
                        return true;
                    }
                }
                stand = _throwCands[0].Pos;
                return true;
            }
            if (_throwCrossCands.Count > 0)
            {
                _throwCrossCands.Sort(_cmpKeyValuePairF);
                Vector3 bestBank = _throwCrossCands[0].Pos;
                Vector3 toT = new Vector3(tgt.x - bestBank.x, 0f, tgt.z - bestBank.z);
                float tmag = toT.magnitude;
                // Nudge target stand 0.45m toward the physical bank rail (still cliff-guarded by NavigateToward)
                // so chef steps flush against the rail rather than stopping 0.5m inboard at quantized grid center!
                stand = (tmag > 1e-3f) ? (bestBank + (toT / tmag) * 0.45f) : bestBank;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Zero-PhysX global pathfinder over the last snapshot's directly-walkable `_reachCells` graph
        /// (handles long detours, multi-story staircases, and upstream-penalized fast travelator loops!).
        /// </summary>
        public static bool TryPlanReachPath(int ci, Vector3 startPos, Vector3 goalPos, bool walkOntoGoal, Vector3[] outWaypoints, out int outCount)
        {
            outCount = 0;
            if (ci < 0 || ci > 1 || outWaypoints == null || outWaypoints.Length == 0) return false;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[al];
            System.Collections.Generic.Dictionary<long, Vector2> travMap = _reachTrav[al];
            if (cells.Count == 0) return false;

            long startKey = ReachKey(Mathf.RoundToInt(startPos.x / REACH_CELL), Mathf.RoundToInt(startPos.z / REACH_CELL));
            int sfp;
            if (!cells.ContainsKey(startKey) || (firstPortals.TryGetValue(startKey, out sfp) && sfp != -1))
            {
                float bestS = 1e9f;
                bool foundS = false;
                foreach (var kv in cells)
                {
                    int fp;
                    if (firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                    if (Mathf.Abs(kv.Value - startPos.y) > 1.35f) continue;
                    int cgx = (int)((kv.Key >> 32) - 1000000);
                    int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                    float d2 = (cgx * REACH_CELL - startPos.x) * (cgx * REACH_CELL - startPos.x)
                             + (cgz * REACH_CELL - startPos.z) * (cgz * REACH_CELL - startPos.z);
                    if (d2 < bestS) { bestS = d2; startKey = kv.Key; foundS = true; }
                }
                if (!foundS || bestS > 2.25f) return false;
            }

            float minDy = walkOntoGoal ? -0.45f : -0.55f;
            float maxDy = walkOntoGoal ? 1.45f : 0.82f;
            float tightR = walkOntoGoal ? 0.70f : 1.35f;
            float maxR = walkOntoGoal ? 1.35f : REACH_INTERACT_R;
            long bestGoal = -1L;
            float bestGoalCost = 1e9f;
            float bestGoalDist = 1e9f;
            bool foundTight = false;

            int lmR, omR;
            GetPhysicsMasks(out lmR, out omR);

            bool hasTrav = (travMap.Count > 0);
            _reachParent.Clear();
            _reachParent[startKey] = -1L;

            // Unified zero-PhysX Dijkstra over directly-walkable `_reachCells` with pure-geometry boundary clearance
            // margin (stays centered on narrow bridges/corridors instead of hugging cliff rims -> eliminates CliffGuard
            // corner bounce on e.g. s_space_6_2!) plus physical travelator direction costs on belt maps.
            _reachCost.Clear();
            _reachOpen.Clear();
            _reachCost[startKey] = 0f;
            _reachOpen.Add(startKey);
            while (_reachOpen.Count > 0)
            {
                int bestIdx = 0;
                float curCost = _reachCost[_reachOpen[0]];
                for (int oi = 1; oi < _reachOpen.Count; oi++)
                {
                    float oc = _reachCost[_reachOpen[oi]];
                    if (oc < curCost) { curCost = oc; bestIdx = oi; }
                }
                long k = _reachOpen[bestIdx];
                _reachOpen[bestIdx] = _reachOpen[_reachOpen.Count - 1];
                _reachOpen.RemoveAt(_reachOpen.Count - 1);
                if (foundTight && curCost >= bestGoalCost) break;

                int gx = (int)((k >> 32) - 1000000);
                int gz = (int)((k & 0xFFFFFFFFL) - 1000000);
                float cy = cells[k];
                float wx = gx * REACH_CELL;
                float wz = gz * REACH_CELL;
                float dyG = goalPos.y - cy;
                float dG = Mathf.Sqrt((wx - goalPos.x) * (wx - goalPos.x) + (wz - goalPos.z) * (wz - goalPos.z));
                if (dyG >= minDy && dyG <= maxDy && dG <= maxR)
                {
                    Vector3 wPos = new Vector3(wx, cy, wz);
                    bool acrossChasm = (!walkOntoGoal && (IsDiagonalCornerPinched(wPos, goalPos, omR) || IsGoalAcrossOpenChasm(wPos, goalPos, lmR, omR)));
                    if (!acrossChasm)
                    {
                        if (dG <= tightR && curCost < bestGoalCost)
                        {
                            bestGoal = k;
                            bestGoalCost = curCost;
                            foundTight = true;
                            continue;
                        }
                        if (!foundTight && (curCost + dG) < bestGoalDist)
                        {
                            bestGoalDist = curCost + dG;
                            bestGoal = k;
                        }
                    }
                }

                Vector2 tv = Vector2.zero;
                bool cellHasTrav = hasTrav && travMap.TryGetValue(k, out tv);
                for (int d = 0; d < 4; d++)
                {
                    int ddx = (d == 0 ? 1 : (d == 1 ? -1 : 0));
                    int ddz = (d == 2 ? 1 : (d == 3 ? -1 : 0));
                    int nx = gx + ddx;
                    int nz = gz + ddz;
                    long nk = ReachKey(nx, nz);
                    float nfy;
                    if (!cells.TryGetValue(nk, out nfy)) continue;
                    int nfp;
                    if (firstPortals.TryGetValue(nk, out nfp) && nfp != -1) continue;
                    if (Mathf.Abs(nfy - cy) > 0.92f) continue;
                    float stepCost = 1.0f;
                    if (hasTrav)
                    {
                        float minVAlong = 0f;
                        float maxVAlong = 0f;
                        bool anyTrav = false;
                        if (cellHasTrav)
                        {
                            float v0 = ddx * tv.x + ddz * tv.y;
                            minVAlong = v0;
                            maxVAlong = v0;
                            anyTrav = true;
                        }
                        Vector2 ntv;
                        if (travMap.TryGetValue(nk, out ntv))
                        {
                            float v1 = ddx * ntv.x + ddz * ntv.y;
                            if (!anyTrav) { minVAlong = v1; maxVAlong = v1; anyTrav = true; }
                            else
                            {
                                if (v1 < minVAlong) minVAlong = v1;
                                if (v1 > maxVAlong) maxVAlong = v1;
                            }
                        }
                        if (anyTrav)
                        {
                            if (minVAlong < -0.5f) stepCost = 1.0f + 5.0f * (-minVAlong);
                            else if (maxVAlong > 0.5f) stepCost = 0.6f;
                            // Keep travelator waypoints centered on narrow 1.20m bridges (matching PlanLocalAStar's +-0.22m
                            // cliff-rim clearance) so 0.60m grid quantization never hugs a cliff rim like x=17.40!
                            float nwx = nx * REACH_CELL;
                            float nwz = nz * REACH_CELL;
                            if (IsPointOpenChasm(new Vector3(nwx + 0.22f, nfy, nwz), nfy, lmR, omR) ||
                                IsPointOpenChasm(new Vector3(nwx - 0.22f, nfy, nwz), nfy, lmR, omR) ||
                                IsPointOpenChasm(new Vector3(nwx, nfy, nwz + 0.22f), nfy, lmR, omR) ||
                                IsPointOpenChasm(new Vector3(nwx, nfy, nwz - 0.22f), nfy, lmR, omR))
                            {
                                stepCost += 12.0f;
                            }
                        }
                    }
                    // Pure-geometry interior clearance margin (zero PhysX): penalize cells bordering missing floor/wall cells.
                    int miss4 = 0;
                    if (!cells.ContainsKey(ReachKey(nx + 1, nz))) miss4++;
                    if (!cells.ContainsKey(ReachKey(nx - 1, nz))) miss4++;
                    if (!cells.ContainsKey(ReachKey(nx, nz + 1))) miss4++;
                    if (!cells.ContainsKey(ReachKey(nx, nz - 1))) miss4++;
                    if (miss4 > 0) stepCost += 0.85f * miss4;
                    int missDiag = 0;
                    if (!cells.ContainsKey(ReachKey(nx + 1, nz + 1))) missDiag++;
                    if (!cells.ContainsKey(ReachKey(nx + 1, nz - 1))) missDiag++;
                    if (!cells.ContainsKey(ReachKey(nx - 1, nz + 1))) missDiag++;
                    if (!cells.ContainsKey(ReachKey(nx - 1, nz - 1))) missDiag++;
                    if (missDiag > 0) stepCost += 0.20f * missDiag;

                    float nextCost = curCost + stepCost;
                    float prevCost;
                    if (!_reachCost.TryGetValue(nk, out prevCost) || nextCost < prevCost)
                    {
                        _reachCost[nk] = nextCost;
                        _reachParent[nk] = k;
                        _reachOpen.Add(nk);
                    }
                }
            }

            if (bestGoal == -1L || bestGoal == startKey) return false;

            _reachPathTmp.Clear();
            long trace = bestGoal;
            int guard = 0;
            while (trace != -1L && trace != startKey && guard++ < 512)
            {
                int tx = (int)((trace >> 32) - 1000000);
                int tz = (int)((trace & 0xFFFFFFFFL) - 1000000);
                float ty = cells[trace];
                _reachPathTmp.Add(new Vector3(tx * REACH_CELL, ty, tz * REACH_CELL));
                long par;
                if (!_reachParent.TryGetValue(trace, out par)) break;
                trace = par;
            }
            if (_reachPathTmp.Count == 0) return false;
            _reachPathTmp.Reverse();

            // Corner-preserving path compression: always retain every direction-change corner so narrow
            // 1-tile bridges (e.g. s_mine_4_3) are never cut diagonally across adjacent chasm corners!
            int nOut = 0;
            int count = _reachPathTmp.Count;
            if (count <= outWaypoints.Length)
            {
                for (int i = 0; i < count; i++) outWaypoints[nOut++] = _reachPathTmp[i];
            }
            else
            {
                int lastKept = -1;
                for (int i = 0; i < count && nOut < outWaypoints.Length - 1; i++)
                {
                    bool isCorner = (i == 0 || i == count - 1);
                    if (!isCorner)
                    {
                        Vector3 dPrev = _reachPathTmp[i] - _reachPathTmp[i - 1];
                        Vector3 dNext = _reachPathTmp[i + 1] - _reachPathTmp[i];
                        if (Mathf.Abs(dPrev.x - dNext.x) > 0.05f || Mathf.Abs(dPrev.z - dNext.z) > 0.05f || Mathf.Abs(dPrev.y - dNext.y) > 0.15f)
                            isCorner = true;
                    }
                    if (isCorner || (i - lastKept) >= 3)
                    {
                        outWaypoints[nOut++] = _reachPathTmp[i];
                        lastKept = i;
                    }
                }
                Vector3 lastPt = _reachPathTmp[count - 1];
                if (nOut == 0 || (outWaypoints[nOut - 1] - lastPt).sqrMagnitude > 0.01f)
                    outWaypoints[nOut++] = lastPt;
            }
            outCount = nOut;
            return nOut > 0;
        }

        private struct KeyValuePairF
        {
            public float Cost;
            public Vector3 Pos;
            public KeyValuePairF(float cost, Vector3 pos) { Cost = cost; Pos = pos; }
        }


        private static void UpdateEverReachCore()
        {
            if (!_reachValid) return;
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null || !st.Go.activeInHierarchy || st.IsLift) continue;
                if (st.Kind == "counter" || st.Kind == "conveyor") continue;
                bool isPt = (st.Portal != null);
                Vector3 tp = (st.Portal != null && st.Portal.m_teleportPoint != null)
                    ? st.Portal.m_teleportPoint.position
                    : st.Go.transform.position;
                float maxDy = isPt ? 1.45f : 0.82f;
                bool r0 = (isPt && st.AcceptsPlayer) ? IsPlayerPortalReachableFor(0, tp, true) : IsReachableFor(0, tp, isPt, -0.55f, maxDy);
                bool r1 = (isPt && st.AcceptsPlayer) ? IsPlayerPortalReachableFor(1, tp, true) : IsReachableFor(1, tp, isPt, -0.55f, maxDy);
                if (r0)
                {
                    _everReachCore0.Add(st.Id);
                    _everReachCoreUnion.Add(st.Id);
                }
                if (r1)
                {
                    _everReachCore1.Add(st.Id);
                    _everReachCoreUnion.Add(st.Id);
                }
            }
            int both = 0;
            foreach (int sid in _everReachCore0)
            {
                if (_everReachCore1.Contains(sid)) both++;
            }
            if (both > _everReachBothCount) _everReachBothCount = both;
        }

        /// <summary>
        /// True while a chef is falling into a chasm / void or waiting far below the floor for the native
        /// PlayerRespawnBehaviour to teleport it back. Such a chef cannot act: the SkillExecutor must treat it
        /// as a passive WAIT (never early-stopping the shared 2-chef macro step) and Python masks it to WAIT.
        /// </summary>
    }
}
