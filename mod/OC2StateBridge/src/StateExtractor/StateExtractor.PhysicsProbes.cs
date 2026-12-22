using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Zero-GC PhysX layer masks, hazard trigger bounds, collider role cache, floor snapping, ProbeCellFast, narrow-seam chasm checks, solid barrier rays, and sinking/moving floor detection.
    /// </summary>
    public static partial class StateExtractor
    {
        private static readonly RaycastHit[] _rayHits = new RaycastHit[16];
        private static readonly Collider[] _overlapCols = new Collider[16];
        private static readonly FieldInfo _fSmSurface =
            typeof(SurfaceMovable).GetField("m_surface", BindingFlags.Instance | BindingFlags.NonPublic);
        private static readonly FieldInfo _fSmPrevSurface =
            typeof(SurfaceMovable).GetField("m_prevSurface", BindingFlags.Instance | BindingFlags.NonPublic);
        private static int _cachedLandscapeMask = ~0;
        private static int _cachedObstacleMask = ~0;
        private static int _cachedThrowObstacleMask = ~0;
        private static int _cachedHazardMask = 0;
        private static readonly System.Collections.Generic.List<Collider> _hazardCols =
            new System.Collections.Generic.List<Collider>(16);
        private static readonly System.Collections.Generic.List<Bounds> _hazardBounds =
            new System.Collections.Generic.List<Bounds>(16);
        private static int _hazardBoundsFrame = -1;
        private static string _cachedMaskScene = "";

        /// <summary>Snap an elevated point (e.g. a portal m_teleportPoint floating +1m above the floor, or a mid-teleport chef) down to the nearest real floor beneath it.</summary>
        public static bool TrySnapToFloor(Vector3 pos, int landscapeMask, out float floorY)
        {
            floorY = pos.y;
            Vector3 origin = new Vector3(pos.x, pos.y + 0.55f, pos.z);
            int nHits = Physics.RaycastNonAlloc(origin, Vector3.down, _rayHits, 2.35f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool found = false;
            float bestY = -1e9f;
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (h.collider == null) continue;
                if (_v4SinkingColIds.Count > 0 && _v4SinkingColIds.Contains(h.collider.GetInstanceID())) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue;
                if (h.point.y > pos.y + 0.45f) continue;
                Travelator trv;
                if ((GetColliderRole(h.collider, out trv) & 2) != 0) continue;
                if (h.point.y > bestY)
                {
                    bestY = h.point.y;
                    floorY = h.point.y;
                    found = true;
                }
            }
            return found;
        }


        public static bool IsStandingOnMovingOrSinkingFloor(Vector3 pos, int landscapeMask)
        {
            Vector3 origin = new Vector3(pos.x, pos.y + 0.55f, pos.z);
            int nHits = Physics.RaycastNonAlloc(origin, Vector3.down, _rayHits, 1.45f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool multiGrid = (GridManager.GetActiveCount() > 1);
            for (int i = 0; i < nHits; i++)
            {
                Collider col = _rayHits[i].collider;
                if (col == null) continue;
                if (Vector3.Dot(_rayHits[i].normal, Vector3.up) < 0.53f) continue;
                if (_v4SinkingColIds.Count > 0 && _v4SinkingColIds.Contains(col.GetInstanceID())) return true;
                if (col.GetComponentInParent<PilotMovement>() != null || IsPilotPlatformId(GetColliderGridId(col))) return true;
                if (multiGrid)
                {
                    GridManager gm = col.GetComponentInParent<GridManager>();
                    if (gm != null && !string.Equals(gm.gameObject.name, "GridManager", StringComparison.Ordinal))
                        return true;
                }
            }
            return false;
        }

        public static bool IsPointOnSinkingFloor(Vector3 pos, int landscapeMask)
        {
            if (_v4SinkingColIds.Count == 0) return false;
            Vector3 origin = new Vector3(pos.x, pos.y + 0.65f, pos.z);
            int nHits = Physics.RaycastNonAlloc(origin, Vector3.down, _rayHits, 1.65f, landscapeMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nHits; i++)
            {
                Collider col = _rayHits[i].collider;
                if (col == null) continue;
                if (_v4SinkingColIds.Contains(col.GetInstanceID())) return true;
            }
            return false;
        }



        private static void ScanHazardColliders()
        {
            _cachedHazardMask = 0;
            _hazardCols.Clear();
            _hazardBounds.Clear();
            _hazardBoundsFrame = -1;
            try
            {
                RespawnCollider[] rcs = UnityEngine.Object.FindObjectsOfType<RespawnCollider>();
                for (int i = 0; i < rcs.Length; i++)
                {
                    if (rcs[i] == null) continue;
                    _cachedHazardMask |= (1 << rcs[i].gameObject.layer);
                    Collider[] cols = rcs[i].GetComponentsInChildren<Collider>(true);
                    if (cols != null)
                    {
                        for (int j = 0; j < cols.Length; j++)
                        {
                            if (cols[j] != null)
                            {
                                _hazardCols.Add(cols[j]);
                                _cachedHazardMask |= (1 << cols[j].gameObject.layer);
                            }
                        }
                    }
                }
            }
            catch { }
        }

        private static void RefreshHazardBoundsIfNeeded()
        {
            int fc = Time.frameCount;
            if (_hazardBoundsFrame == fc) return;
            _hazardBoundsFrame = fc;
            _hazardBounds.Clear();
            for (int i = 0; i < _hazardCols.Count; i++)
            {
                Collider c = _hazardCols[i];
                if (c != null && c.enabled && c.gameObject.activeInHierarchy)
                {
                    _hazardBounds.Add(c.bounds);
                }
            }
        }

        private static bool HasHazardTriggerAt(Vector3 center, float radius)
        {
            if (_cachedHazardMask == 0) return false;
            if (_hazardCols.Count > 0)
            {
                RefreshHazardBoundsIfNeeded();
                bool anyAabb = false;
                for (int i = 0; i < _hazardBounds.Count; i++)
                {
                    Bounds b = _hazardBounds[i];
                    Vector3 bmin = b.min;
                    Vector3 bmax = b.max;
                    if (center.x >= bmin.x - radius && center.x <= bmax.x + radius
                        && center.y >= bmin.y - radius && center.y <= bmax.y + radius
                        && center.z >= bmin.z - radius && center.z <= bmax.z + radius)
                    {
                        anyAabb = true;
                        break;
                    }
                }
                if (!anyAabb) return false;
            }
            int nTrig = Physics.OverlapSphereNonAlloc(center, radius, _overlapCols, _cachedHazardMask, QueryTriggerInteraction.Collide);
            for (int i = 0; i < nTrig; i++)
            {
                Collider hc = _overlapCols[i];
                if (hc == null) continue;
                Travelator dummy;
                if ((GetColliderRole(hc, out dummy) & 1) != 0) return true;
            }
            return false;
        }

        private static void EnsurePhysicsMasks(string curScene)
        {
            if (curScene == _cachedMaskScene) return;
            _cachedMaskScene = curScene;
            _colRoleCache.Clear();
            _colTravCache.Clear();
            _cachedLandscapeMask = ~0;
            _cachedObstacleMask = ~0;
            _cachedThrowObstacleMask = ~0;
            ScanHazardColliders();
            int playerLayer = -1;
            if (_players != null && _players.Length > 0 && _players[0] != null)
            {
                GroundCast gc = _players[0].GetComponent<GroundCast>();
                if (gc != null)
                {
                    object lm = GetField(gc, "m_landscapeMask");
                    if (lm is LayerMask) _cachedLandscapeMask = ((LayerMask)lm).value;
                }
                playerLayer = _players[0].layer;
                int mask = 0;
                for (int l = 0; l < 32; l++)
                {
                    if (l == playerLayer) continue;
                    if (!Physics.GetIgnoreLayerCollision(playerLayer, l)) mask |= (1 << l);
                }
                if (mask != 0) _cachedObstacleMask = mask;
            }
            // v4.6 Throw LOS obstacle mask from Unity's own collision matrix for Layer "Attachments" (Layer 14):
            // ignores player-only invisible raft/chasm/table containment walls (TableBlock, Water, PlateStationBlock, etc.)
            // that thrown items fly right over, while blocking on real solid walls (Walls, Default, Ground).
            int attachLayer = LayerMask.NameToLayer("Attachments");
            int heldLayer = LayerMask.NameToLayer("HeldAttachments");
            int tmask = 0;
            if (attachLayer >= 0)
            {
                for (int l = 0; l < 32; l++)
                {
                    if (l == attachLayer || l == heldLayer || l == playerLayer) continue;
                    if (!Physics.GetIgnoreLayerCollision(attachLayer, l)) tmask |= (1 << l);
                }
            }
            _cachedThrowObstacleMask = (tmask != 0) ? tmask : _cachedObstacleMask;
        }

        private static byte GetColliderRole(Collider col, out Travelator trav)
        {
            trav = null;
            int id = col.GetInstanceID();
            byte role;
            if (_colRoleCache.TryGetValue(id, out role))
            {
                if ((role & 8) != 0) _colTravCache.TryGetValue(id, out trav);
                return role;
            }
            Transform tr = col.transform;
            role = 0;
            bool isResp = tr.GetComponentInParent<RespawnCollider>() != null;
            if (isResp) role |= 1;
            if (isResp
                || tr.GetComponentInParent<ClientAttachStation>() != null
                || tr.GetComponentInParent<RubbishBin>() != null
                || tr.GetComponentInParent<PickupItemSpawner>() != null
                || tr.GetComponentInParent<PlayerControls>() != null
                || tr.GetComponentInParent<PhysicalAttachment>() != null)
            {
                role |= 2;
            }
            if (isResp
                || tr.GetComponentInParent<PlayerControls>() != null
                || tr.GetComponentInParent<PhysicalAttachment>() != null
                || tr.GetComponentInParent<Teleportal>() != null)
            {
                role |= 4;
            }
            Travelator t = tr.GetComponentInParent<Travelator>();
            if (t != null)
            {
                role |= 8;
                _colTravCache[id] = t;
                trav = t;
            }
            _colRoleCache[id] = role;
            return role;
        }

        public static void GetPhysicsMasks(out int landscapeMask, out int obstacleMask)
        {
            EnsurePhysicsMasks(SceneManager.GetActiveScene().name);
            landscapeMask = _cachedLandscapeMask;
            obstacleMask = _cachedObstacleMask;
        }

        public static int GetThrowObstacleMask()
        {
            EnsurePhysicsMasks(SceneManager.GetActiveScene().name);
            return _cachedThrowObstacleMask;
        }

        /// <summary>Zero-GC, cached-role single-cell physical probe used by both Ego Grid & SkillExecutor local A*.</summary>
        public static byte ProbeCellFast(Vector3 cellXZ, float refY, int landscapeMask, int obstacleMask,
            out float floorY, out Vector2 travVel)
        {
            // Bitmask: bit0=walkable, bit1=solid_high, bit2=counter_low, bit3=hazard, bit4=travelator
            floorY = refY;
            travVel = Vector2.zero;
            Vector3 origin = new Vector3(cellXZ.x, refY + 1.35f, cellXZ.z);
            int nHits = Physics.SphereCastNonAlloc(origin, 0.24f, Vector3.down, _rayHits, 2.7f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool foundFloor = false;
            float bestY = -1e9f;
            Collider floorCol = null;
            Travelator floorTrav = null;
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (h.collider == null) continue;
                if (_v4SinkingColIds.Count > 0 && _v4SinkingColIds.Contains(h.collider.GetInstanceID())) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue;
                float dy = Mathf.Abs(h.point.y - refY);
                if (dy > 0.90f) continue;
                Travelator trv;
                byte role = GetColliderRole(h.collider, out trv);
                if ((role & 2) != 0) continue;
                // Always pick the HIGHEST walkable surface within +-0.90m of refY so stairs/ramps/raised platforms
                // built over a continuous base Y=0 sub-floor (s_wizard_3_1, s_wizard_3_2) return the top walkable
                // stair surface instead of the buried sub-floor underneath!
                if (!foundFloor || h.point.y > bestY)
                {
                    bestY = h.point.y;
                    floorY = h.point.y;
                    floorCol = h.collider;
                    floorTrav = trv;
                    foundFloor = true;
                }
            }

            byte flags = 0;
            float probeBaseY = foundFloor ? floorY : refY;

            // Check hazard / RespawnCollider trigger (AABB-prefiltered -> zero PhysX cost on 99% of floor cells!)
            bool isHazard = HasHazardTriggerAt(new Vector3(cellXZ.x, probeBaseY + 0.30f, cellXZ.z), 0.22f);
            if (isHazard) flags |= 8;

            // Check torso obstacle (high wall vs low counter); center at +0.65m r=0.24m (bottom +0.41m)
            // still catches every 0.50m+ counter & wall while clearing adjacent risers on steep staircases!
            bool solidHigh = false;
            bool counterLow = false;
            int nObs = Physics.OverlapSphereNonAlloc(new Vector3(cellXZ.x, probeBaseY + 0.65f, cellXZ.z), 0.24f, _overlapCols, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nObs; i++)
            {
                Collider col = _overlapCols[i];
                if (col == null || col == floorCol) continue;
                if (col.isTrigger) continue;
                if (col.bounds.max.y <= probeBaseY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                if (col.bounds.max.y > probeBaseY + 1.25f)
                {
                    solidHigh = true;
                }
                else
                {
                    counterLow = true;
                }
            }
            if (solidHigh) flags |= 2;
            else if (counterLow) flags |= 4;

            if (foundFloor && !isHazard) flags |= 32; // hasSafeFloor (independent of wall/counter blocking!)
            if (foundFloor && !isHazard && !solidHigh && !counterLow)
            {
                flags |= 1; // walkable
                if (floorTrav != null)
                {
                    try
                    {
                        Vector3 tv = floorTrav.CalculateVelocityAtPoint(new Vector3(cellXZ.x, floorY, cellXZ.z), null);
                        if (tv.x * tv.x + tv.z * tv.z > 0.01f)
                        {
                            flags |= 16;
                            travVel = new Vector2(tv.x, tv.z);
                        }
                    }
                    catch { }
                }
            }
            return flags;
        }

        public static bool TryGetFloorY(Vector3 pt, float refY, int landscapeMask, out float fy)
        {
            return HasExactFloorPoint(pt, refY, landscapeMask, out fy);
        }

        public static bool HasPilotPlatforms()
        {
            return _v4Platforms.Count > 0;
        }

        public static bool IsPilotPlatformId(int gridId)
        {
            if (gridId == 0) return false;
            for (int i = 0; i < _v4Platforms.Count; i++)
            {
                if (_v4Platforms[i].Id == gridId) return true;
            }
            return false;
        }

        private static void UpdateDynamicGridVelocities(float nowT)
        {
            int nGrids = GridManager.GetActiveCount();
            int nPlats = _v4Platforms.Count;
            if (nGrids <= 1 && nPlats == 0)
            {
                _dynGridVel.Clear();
                _dynGridPrevTime = nowT;
                return;
            }
            float dt = (_dynGridPrevTime >= 0f) ? (nowT - _dynGridPrevTime) : 0f;
            if (_dynGridPrevTime >= 0f && dt <= 1e-3f) return;
            bool validDt = (dt > 1e-3f && dt < 2.0f);
            _dynGridPrevTime = nowT;
            if (nGrids > 1)
            {
                for (int i = 0; i < nGrids; i++)
                {
                    GridManager gm = GridManager.GetActive(i);
                    if (gm == null || !gm.gameObject.activeInHierarchy) continue;
                    int gid = gm.GetInstanceID();
                    Vector3 curPos = gm.transform.position;
                    Vector3 prevPos;
                    if (validDt && _dynGridPrevPos.TryGetValue(gid, out prevPos))
                    {
                        float vx = Mathf.Clamp((curPos.x - prevPos.x) / dt, -12f, 12f);
                        float vz = Mathf.Clamp((curPos.z - prevPos.z) / dt, -12f, 12f);
                        if (vx * vx + vz * vz > 0.04f)
                            _dynGridVel[gid] = new Vector2(vx, vz);
                        else
                            _dynGridVel.Remove(gid);
                    }
                    _dynGridPrevPos[gid] = curPos;
                }
            }
            for (int i = 0; i < nPlats; i++)
            {
                CachedPlatformInfo pi = _v4Platforms[i];
                if (pi.Go == null || !pi.Go.activeInHierarchy) continue;
                int pid = pi.Id;
                Vector3 curPos = pi.Go.transform.position;
                bool setVel = false;
                Rigidbody prb = pi.Go.GetComponent<Rigidbody>();
                if (prb != null && !prb.isKinematic)
                {
                    Vector3 rv = prb.velocity;
                    if (rv.x * rv.x + rv.z * rv.z > 0.04f)
                    {
                        _dynGridVel[pid] = new Vector2(Mathf.Clamp(rv.x, -12f, 12f), Mathf.Clamp(rv.z, -12f, 12f));
                        setVel = true;
                    }
                }
                Vector3 prevPos;
                if (!setVel && validDt && _dynGridPrevPos.TryGetValue(pid, out prevPos))
                {
                    float vx = Mathf.Clamp((curPos.x - prevPos.x) / dt, -12f, 12f);
                    float vz = Mathf.Clamp((curPos.z - prevPos.z) / dt, -12f, 12f);
                    if (vx * vx + vz * vz > 0.04f)
                    {
                        _dynGridVel[pid] = new Vector2(vx, vz);
                        setVel = true;
                    }
                }
                if (!setVel) _dynGridVel.Remove(pid);
                _dynGridPrevPos[pid] = curPos;
            }
        }

        private static int GetColliderGridId(Collider col)
        {
            if (col == null) return 0;
            int cid = col.GetInstanceID();
            int gid;
            if (_colGridIdCache.TryGetValue(cid, out gid)) return gid;
            int plId;
            if (_v4PlatformColToId.TryGetValue(cid, out plId))
            {
                _colGridIdCache[cid] = plId;
                return plId;
            }
            if (_v4PlatformRootToId.Count > 0)
            {
                Transform tr = col.transform;
                while (tr != null)
                {
                    if (_v4PlatformRootToId.TryGetValue(tr.gameObject.GetInstanceID(), out plId))
                    {
                        _colGridIdCache[cid] = plId;
                        return plId;
                    }
                    tr = tr.parent;
                }
            }
            PilotMovement pm = col.GetComponentInParent<PilotMovement>();
            if (pm != null && pm.gameObject != null)
            {
                gid = pm.gameObject.GetInstanceID();
            }
            else
            {
                GridManager gm = col.GetComponentInParent<GridManager>();
                gid = (gm != null) ? gm.GetInstanceID() : 0;
            }
            _colGridIdCache[cid] = gid;
            return gid;
        }

        public static Vector2 GetGridVelocityXZ(int gridId)
        {
            if (gridId == 0) return Vector2.zero;
            Vector2 v;
            return _dynGridVel.TryGetValue(gridId, out v) ? v : Vector2.zero;
        }

        private static Vector2 GetColliderMotionVelXZ(Collider col, int gridId)
        {
            Vector2 gv = GetGridVelocityXZ(gridId);
            if (gv.sqrMagnitude > 0.01f) return gv;
            if (col != null && _dynColVelXZ.Count > 0)
            {
                Vector2 cv;
                if (_dynColVelXZ.TryGetValue(col.GetInstanceID(), out cv)) return cv;
            }
            return Vector2.zero;
        }

        public static void GetChefFloorMotion(GameObject pgo, out int selfGridId, out Vector2 selfFloorVel)
        {
            selfGridId = 0;
            selfFloorVel = Vector2.zero;
            if (pgo == null || (GridManager.GetActiveCount() <= 1 && _v4Platforms.Count == 0 && _dynColVelXZ.Count == 0)) return;
            try
            {
                GroundCast gc = pgo.GetComponent<GroundCast>();
                Collider gcol = (gc != null && gc.HasGroundContact()) ? gc.GetGroundCollider() : null;
                if (gcol != null)
                {
                    selfGridId = GetColliderGridId(gcol);
                    selfFloorVel = GetColliderMotionVelXZ(gcol, selfGridId);
                    return;
                }
                if (_v4PlatformRootToId.Count > 0)
                {
                    Transform tr = pgo.transform.parent;
                    while (tr != null)
                    {
                        int plId;
                        if (_v4PlatformRootToId.TryGetValue(tr.gameObject.GetInstanceID(), out plId))
                        {
                            selfGridId = plId;
                            selfFloorVel = GetGridVelocityXZ(selfGridId);
                            return;
                        }
                        tr = tr.parent;
                    }
                }
                PilotMovement ppm = pgo.transform.GetComponentInParent<PilotMovement>();
                if (ppm != null && ppm.gameObject != null)
                {
                    selfGridId = ppm.gameObject.GetInstanceID();
                    selfFloorVel = GetGridVelocityXZ(selfGridId);
                    return;
                }
                int lm, om;
                GetPhysicsMasks(out lm, out om);
                float fy;
                Collider fcol;
                if (HasExactFloorPointWithCol(pgo.transform.position, pgo.transform.position.y, lm, out fy, out fcol) && fcol != null)
                {
                    selfGridId = GetColliderGridId(fcol);
                    selfFloorVel = GetColliderMotionVelXZ(fcol, selfGridId);
                    return;
                }
                GridManager pgm = pgo.transform.GetComponentInParent<GridManager>();
                if (pgm != null)
                {
                    selfGridId = pgm.GetInstanceID();
                    selfFloorVel = GetGridVelocityXZ(selfGridId);
                }
            }
            catch { }
        }

        public static bool HasActiveMovingFloors()
        {
            return _dynGridVel.Count > 0 || _dynColVelXZ.Count > 0;
        }

        private static bool HasExactFloorPointWithCol(Vector3 pt, float refY, int landscapeMask, out float fy, out Collider bestCol)
        {
            Vector3 origin = new Vector3(pt.x, refY + 1.05f, pt.z);
            int nHits = Physics.RaycastNonAlloc(origin, Vector3.down, _rayHits, 2.25f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool hasFloor = false;
            fy = refY;
            bestCol = null;
            float bestY = -1e9f;
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (h.collider == null) continue;
                if (_v4SinkingColIds.Count > 0 && _v4SinkingColIds.Contains(h.collider.GetInstanceID())) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue;
                float dy = Mathf.Abs(h.point.y - refY);
                if (dy > 0.90f) continue;
                Travelator trv;
                if ((GetColliderRole(h.collider, out trv) & 2) != 0) continue;
                if (!hasFloor || h.point.y > bestY)
                {
                    bestY = h.point.y;
                    fy = h.point.y;
                    bestCol = h.collider;
                    hasFloor = true;
                }
            }
            return hasFloor;
        }

        private static bool HasExactFloorPoint(Vector3 pt, float refY, int landscapeMask, out float fy)
        {
            Collider dummy;
            return HasExactFloorPointWithCol(pt, refY, landscapeMask, out fy, out dummy);
        }

        private static bool IsBridgedNarrowSeam(Vector3 pt, float refY, int landscapeMask)
        {
            // Pure capsule geometry (Overcooked! 2 chef CapsuleCollider radius = 0.40m, diameter = 0.80m):
            // Scan both X and Z axes with fine 0.10m steps {0.10, 0.20, 0.30, 0.40}m on each side.
            // Max bridged gap <= 0.52m: keeps static hemispherical drop <= 0.09m (safe across docked rafts/platforms
            // like s_balloon_1_5 ~0.25-0.36m and docked Raft1<->Raft2 ~0.44m) while strictly rejecting wider
            // 0.61-0.65m river gaps where the hemispherical capsule bottom sags >=0.16m onto a 53-deg lip into KillPlaneWater!
            for (int axis = 0; axis < 2; axis++)
            {
                float dNeg = -1f, fyNeg = 0f;
                for (int s = 1; s <= 4; s++)
                {
                    float d = s * 0.10f;
                    Vector3 q = (axis == 0) ? new Vector3(pt.x - d, pt.y, pt.z) : new Vector3(pt.x, pt.y, pt.z - d);
                    float fy;
                    if (HasExactFloorPoint(q, refY, landscapeMask, out fy))
                    {
                        dNeg = d;
                        fyNeg = fy;
                        break;
                    }
                }
                if (dNeg < 0f) continue;

                float maxPos = 0.52f - dNeg + 0.005f;
                for (int s = 1; s <= 4; s++)
                {
                    float d = s * 0.10f;
                    if (d > maxPos) break;
                    Vector3 q = (axis == 0) ? new Vector3(pt.x + d, pt.y, pt.z) : new Vector3(pt.x, pt.y, pt.z + d);
                    float fy;
                    if (HasExactFloorPoint(q, refY, landscapeMask, out fy) && Mathf.Abs(fyNeg - fy) <= 0.65f)
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        /// <summary>
        /// Zero-GC exact cliff/chasm check with narrow-seam tolerance (v4.6).
        /// Preserves 0.00m sharp cliff detection on true ledges (no SphereCast overhang), while recognizing
        /// narrow coplanar collider seams (<=0.35m each side, < chef 0.80m capsule diameter) between docked
        /// platforms (e.g. s_balloon_1_5 at x~15.8) so they never become invisible walls!
        /// </summary>
        private static bool HasReachTorsoObstacle(float x, float baseY, float z, Collider floorCol, int obstacleMask)
        {
            int nObs = Physics.OverlapSphereNonAlloc(new Vector3(x, baseY + 0.65f, z), 0.24f, _overlapCols, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nObs; i++)
            {
                Collider col = _overlapCols[i];
                if (col == null || col == floorCol || col.isTrigger) continue;
                if (col.bounds.max.y <= baseY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                return true;
            }
            return false;
        }

        private static bool HasSolidObstacleAt(Vector3 pt, float refY, int obstacleMask)
        {
            int nObs = Physics.OverlapSphereNonAlloc(new Vector3(pt.x, refY + 0.58f, pt.z), 0.10f, _overlapCols, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nObs; i++)
            {
                Collider col = _overlapCols[i];
                if (col == null || col.isTrigger) continue;
                if (col.bounds.max.y <= refY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Zero-GC distance along unit `dirXZ` from `origin` to the nearest solid blocking barrier (wall/counter/railing,
        /// excluding triggers, floor-level ledges <= refY+0.22, and players/items/portals/respawns), also returning
        /// the horizontal hit normal so CliffGuard can check wall-slide tangent trajectories around cliff corners.
        /// Returns `maxDist + 1f` if no solid barrier blocks the ray within `maxDist`.
        /// </summary>
        public static float DistanceToSolidBarrier(Vector3 origin, Vector3 dirXZ, float maxDist, float refY, int obstacleMask, out Vector3 hitNormalXZ)
        {
            hitNormalXZ = Vector3.zero;
            Vector3 ro = new Vector3(origin.x, refY + 0.58f, origin.z);
            int nHits = Physics.RaycastNonAlloc(ro, dirXZ, _rayHits, maxDist, obstacleMask, QueryTriggerInteraction.Ignore);
            float best = maxDist + 1f;
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                Collider col = h.collider;
                if (col == null || col.isTrigger) continue;
                if (col.bounds.max.y <= refY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                if (h.distance < best)
                {
                    best = h.distance;
                    hitNormalXZ = new Vector3(h.normal.x, 0f, h.normal.z);
                }
            }
            if (hitNormalXZ.sqrMagnitude > 1e-4f) hitNormalXZ.Normalize();
            return best;
        }

        public static float DistanceToSolidBarrier(Vector3 origin, Vector3 dirXZ, float maxDist, float refY, int obstacleMask)
        {
            Vector3 dummyN;
            return DistanceToSolidBarrier(origin, dirXZ, maxDist, refY, obstacleMask, out dummyN);
        }

        /// <summary>
        /// Pure-geometry check whether an uncrossable open chasm (>= 0.90m contiguous floor-and-counter-free void
        /// or a RespawnCollider hazard) separates standing cell `standPos` from station/item `goalPos`.
        /// Distinguishes true >= 1.20m mine trenches / rivers from narrow <= 0.65m docking seams (e.g. s_balloon_2_2
        /// docked shuttle counters) that Unity's native pickup/placement range legitimately reaches across.
        /// </summary>
        public static bool IsGoalAcrossOpenChasm(Vector3 standPos, Vector3 goalPos, int landscapeMask, int obstacleMask)
        {
            float dx = goalPos.x - standPos.x;
            float dz = goalPos.z - standPos.z;
            float dist = Mathf.Sqrt(dx * dx + dz * dz);
            if (dist < 0.95f) return false;
            float invD = 1f / dist;
            float ux = dx * invD;
            float uz = dz * invD;
            float refY = standPos.y;
            const float ds = 0.16f;
            float voidRun = 0f;
            for (float s = 0.20f; s <= dist - 0.20f; s += ds)
            {
                Vector3 q = new Vector3(standPos.x + ux * s, refY, standPos.z + uz * s);
                float fy;
                bool hasFloor = HasExactFloorPoint(q, refY, landscapeMask, out fy);
                float baseY = hasFloor ? fy : refY;
                if (HasHazardTriggerAt(new Vector3(q.x, baseY + 0.30f, q.z), 0.22f))
                    return true;
                if (hasFloor)
                {
                    if (Mathf.Abs(fy - refY) <= 0.65f) refY = fy;
                    voidRun = 0f;
                }
                else if (HasSolidObstacleAt(q, refY, obstacleMask))
                {
                    voidRun = 0f;
                }
                else
                {
                    voidRun += ds;
                    if (voidRun >= 0.90f) return true;
                }
            }
            return false;
        }

        /// <summary>
        /// Pure-physics travelator coasting guard: verifies whether coasting `(0,0)` along `liveTv` stays strictly
        /// on safe floor (or stops safely against a real solid barrier/wall) for `horizon` meters.
        /// When `allowTurnPivot=true` (active navigation), recognizes a connected 90-deg turning Travelator tile
        /// `0.35-0.75m` ahead whose outgoing leg is chasm-free (while still requiring solid floor >=0.90m straight ahead
        /// so the chef enters the turning tile cleanly without ever overshooting its far outer rim).
        /// </summary>
        private static readonly float[] _coastCheckDists = new float[] { 0.35f, 0.70f, 1.05f, 1.35f, 1.65f, 1.95f, 2.30f, 2.65f };

        public static bool IsTravelatorCoastSafeAhead(Vector3 pPos, Vector2 liveTv, int landscapeMask, int obstacleMask, float horizon = 1.55f, bool allowTurnPivot = false)
        {
            float tv2 = liveTv.sqrMagnitude;
            if (tv2 <= 1.0f) return false;
            float tvMag = Mathf.Sqrt(tv2);
            Vector3 tvDir = new Vector3(liveTv.x / tvMag, 0f, liveTv.y / tvMag);
            Vector3 perp = new Vector3(-tvDir.z, 0f, tvDir.x);
            float baseY = pPos.y;
            float fy0;
            if (TryGetFloorY(pPos, pPos.y, landscapeMask, out fy0)) baseY = fy0;

            float wallDist = DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), tvDir, horizon + 0.10f, baseY, obstacleMask);
            float[] checkDists = _coastCheckDists;
            for (int i = 0; i < checkDists.Length; i++)
            {
                float d = checkDists[i];
                if (d > horizon + 0.02f || d > wallDist) break;
                Vector3 q = new Vector3(pPos.x + tvDir.x * d, baseY, pPos.z + tvDir.z * d);
                if (IsPointOpenChasm(q, baseY, landscapeMask, obstacleMask))
                    return false;
                if (i <= 3)
                {
                    // +-0.16m shoulder check catches off-center drift near side cliffs without rejecting 1.20m belt lanes.
                    if (IsPointOpenChasm(new Vector3(q.x + perp.x * 0.16f, baseY, q.z + perp.z * 0.16f), baseY, landscapeMask, obstacleMask)) return false;
                    if (IsPointOpenChasm(new Vector3(q.x - perp.x * 0.16f, baseY, q.z - perp.z * 0.16f), baseY, landscapeMask, obstacleMask)) return false;
                }
                if (allowTurnPivot && i <= 1 && (tvMag < 3.5f || wallDist <= 1.45f))
                {
                    float qFy; Vector2 qTv;
                    byte qFl = ProbeCellFast(q, baseY, landscapeMask, obstacleMask, out qFy, out qTv);
                    if ((qFl & 16) != 0 && qTv.sqrMagnitude > 1.0f)
                    {
                        float qMag = qTv.magnitude;
                        Vector3 qDir = new Vector3(qTv.x / qMag, 0f, qTv.y / qMag);
                        if (tvDir.x * qDir.x + tvDir.z * qDir.z < 0.70f)
                        {
                            // Connected 90-deg travelator bend right ahead: safe to ride onto the turning tile
                            // while >=0.90m of solid floor still separates us from any outer chasm (lets chef reach
                            // the turning tile center without premature inner-corner cutting!) AND the outgoing
                            // perpendicular leg (with +-0.20m shoulders) is chasm-free!
                            Vector3 qPerp = new Vector3(-qDir.z, 0f, qDir.x);
                            bool frontClear = (0.90f > wallDist) ||
                                !IsPointOpenChasm(new Vector3(pPos.x + tvDir.x * 0.90f, baseY, pPos.z + tvDir.z * 0.90f), baseY, landscapeMask, obstacleMask);
                            Vector3 out1 = new Vector3(q.x + qDir.x * 0.55f, qFy, q.z + qDir.z * 0.55f);
                            if (frontClear &&
                                !IsPointOpenChasm(out1, qFy, landscapeMask, obstacleMask) &&
                                !IsPointOpenChasm(new Vector3(out1.x + qPerp.x * 0.20f, qFy, out1.z + qPerp.z * 0.20f), qFy, landscapeMask, obstacleMask) &&
                                !IsPointOpenChasm(new Vector3(out1.x - qPerp.x * 0.20f, qFy, out1.z - qPerp.z * 0.20f), qFy, landscapeMask, obstacleMask) &&
                                !IsPointOpenChasm(new Vector3(q.x + qDir.x * 1.05f, qFy, q.z + qDir.z * 1.05f), qFy, landscapeMask, obstacleMask))
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            return true;
        }

        public static bool HasAnyFloorIncludingSinking(Vector3 pt, float refY, int landscapeMask)
        {
            Vector3 origin = new Vector3(pt.x, refY + 1.05f, pt.z);
            int nHits = Physics.RaycastNonAlloc(origin, Vector3.down, _rayHits, 2.65f, landscapeMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (h.collider == null) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue;
                if (Mathf.Abs(h.point.y - refY) > 1.50f) continue;
                Travelator trv;
                if ((GetColliderRole(h.collider, out trv) & 2) != 0) continue;
                if (HasHazardTriggerAt(new Vector3(pt.x, h.point.y + 0.30f, pt.z), 0.25f)) continue;
                return true;
            }
            return false;
        }

        public static bool IsPointOpenChasmWithFloor(Vector3 pt, float refY, int landscapeMask, int obstacleMask,
            int requireObsGridId, out bool hasExactFloor, out float exactFy, out Collider exactCol)
        {
            hasExactFloor = HasExactFloorPointWithCol(pt, refY, landscapeMask, out exactFy, out exactCol);

            float baseY = hasExactFloor ? exactFy : refY;
            if (HasHazardTriggerAt(new Vector3(pt.x, baseY + 0.30f, pt.z), 0.25f))
                return true;

            if (hasExactFloor) return false;

            // Asymmetric bracketed narrow-seam check (<=0.52m, matching chef 0.40m capsule radius):
            // bridges docked platform seams while rejecting >=0.61m river/chasm gaps.
            if (IsBridgedNarrowSeam(pt, refY, landscapeMask))
                return false;

            // No floor underneath: safe ONLY if a solid barrier (wall/counter) tightly occupies `pt` itself (<=0.08m),
            // AND when standing on a PilotMovement platform (`requireObsGridId != 0`), never let an off-platform
            // outer-ring counter mask an open pit between the moving platform rim and the outer wall!
            int nObs = Physics.OverlapSphereNonAlloc(new Vector3(pt.x, refY + 0.58f, pt.z), 0.08f, _overlapCols, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nObs; i++)
            {
                Collider col = _overlapCols[i];
                if (col == null || col.isTrigger) continue;
                if (col.bounds.max.y <= refY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                if (requireObsGridId != 0 && GetColliderGridId(col) != requireObsGridId) continue;
                return false;
            }
            return true;
        }

        public static bool IsPointOpenChasm(Vector3 pt, float refY, int landscapeMask, int obstacleMask, int requireObsGridId = 0)
        {
            bool dummyEx;
            float dummyFy;
            Collider dummyCol;
            return IsPointOpenChasmWithFloor(pt, refY, landscapeMask, obstacleMask, requireObsGridId, out dummyEx, out dummyFy, out dummyCol);
        }

        /// <summary>
        /// Pure Galilean-kinematics moving-floor chasm check (zero duplicate floor raycasts: reuses `HasExactFloorPointWithCol`
        /// across both the base chasm check, Galilean moving-floor check, and caller's next-step floor/travelator update!).
        /// </summary>
        public static bool IsPointOpenChasmMovingWithFloor(Vector3 pt, float refY, int landscapeMask, int obstacleMask,
            int selfGridId, Vector2 selfFloorVel, float lookaheadSec,
            out bool hasExact, out float exactFy, out Collider exactCol)
        {
            int reqObsGid = (selfGridId != 0 && IsPilotPlatformId(selfGridId)) ? selfGridId : 0;
            if (IsPointOpenChasmWithFloor(pt, refY, landscapeMask, obstacleMask, reqObsGid, out hasExact, out exactFy, out exactCol))
                return true;
            if ((_dynGridVel.Count == 0 && _dynColVelXZ.Count == 0) || lookaheadSec <= 0.01f) return false;
            if (hasExact && exactCol != null)
            {
                int hitGid = GetColliderGridId(exactCol);
                Vector2 hitVel = GetColliderMotionVelXZ(exactCol, hitGid);
                if (hitGid != selfGridId || (hitVel - selfFloorVel).sqrMagnitude > 0.04f)
                {
                    Vector2 relShift = (selfFloorVel - hitVel) * lookaheadSec;
                    if (relShift.sqrMagnitude > 0.01f)
                    {
                        Vector3 ptFuture = new Vector3(pt.x + relShift.x, exactFy, pt.z + relShift.y);
                        if (IsPointOpenChasm(ptFuture, exactFy, landscapeMask, obstacleMask, reqObsGid))
                            return true;
                    }
                }
                else if (reqObsGid != 0 && selfFloorVel.sqrMagnitude > 0.04f)
                {
                    Vector3 ptPlatFuture = new Vector3(pt.x - selfFloorVel.x * lookaheadSec, exactFy, pt.z - selfFloorVel.y * lookaheadSec);
                    if (IsPointOpenChasm(ptPlatFuture, exactFy, landscapeMask, obstacleMask, reqObsGid))
                        return true;
                }
            }
            else if (!hasExact && selfFloorVel.sqrMagnitude > 0.25f)
            {
                Vector3 ptCarried = new Vector3(pt.x + selfFloorVel.x * lookaheadSec, refY, pt.z + selfFloorVel.y * lookaheadSec);
                if (IsPointOpenChasm(ptCarried, refY, landscapeMask, obstacleMask, reqObsGid))
                    return true;
            }
            return false;
        }

        public static bool IsPointOpenChasmMoving(Vector3 pt, float refY, int landscapeMask, int obstacleMask,
            int selfGridId, Vector2 selfFloorVel, float lookaheadSec)
        {
            bool dummyEx;
            float dummyFy;
            Collider dummyCol;
            return IsPointOpenChasmMovingWithFloor(pt, refY, landscapeMask, obstacleMask, selfGridId, selfFloorVel, lookaheadSec, out dummyEx, out dummyFy, out dummyCol);
        }

        public static bool HasSafeFloorBeneath(Vector3 pos, int landscapeMask, float maxDrop)
        {
            Vector3 origin = new Vector3(pos.x, pos.y + 0.35f, pos.z);
            int nHits = Physics.SphereCastNonAlloc(origin, 0.18f, Vector3.down, _rayHits, maxDrop + 0.35f, landscapeMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (h.collider == null) continue;
                if (_v4SinkingColIds.Count > 0 && _v4SinkingColIds.Contains(h.collider.GetInstanceID())) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue;
                if (h.point.y > pos.y + 0.15f) continue;
                if (pos.y - h.point.y > maxDrop) continue;
                Travelator trv;
                if ((GetColliderRole(h.collider, out trv) & 2) != 0) continue;
                if (HasHazardTriggerAt(new Vector3(pos.x, h.point.y + 0.30f, pos.z), 0.25f)) continue;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Reads Unity's exact SurfaceMovable surface chain (m_surface, m_prevSurface, live velocity)
        /// so forward rollouts reproduce Travelator.CalculateForPrevSurface continuity across 90-deg bends.
        /// </summary>
        internal static void GetChefSurfaceState(GameObject pgo, out IMovingSurface curSurf, out IMovingSurface prevSurf, out Vector2 liveVel)
        {
            curSurf = null;
            prevSurf = null;
            liveVel = Vector2.zero;
            if (pgo == null || !_sceneHasTravelators) return;
            SurfaceMovable sm = pgo.GetComponent<SurfaceMovable>();
            if (sm == null) return;
            Vector3 sv = sm.GetVelocity();
            if (sv.x * sv.x + sv.z * sv.z > 0.04f)
                liveVel = new Vector2(sv.x, sv.z);
            try
            {
                if (_fSmSurface != null) curSurf = _fSmSurface.GetValue(sm) as IMovingSurface;
                if (_fSmPrevSurface != null) prevSurf = _fSmPrevSurface.GetValue(sm) as IMovingSurface;
            }
            catch { }
        }

        /// <summary>Zero-raycast travelator velocity evaluation from an already-hit floor collider.</summary>
        internal static Vector2 EvalTravelatorOnCol(Collider hitCol, Vector3 pt, float hitY, IMovingSurface curSurf, IMovingSurface prevSurf, out IMovingSurface hitSurf)
        {
            hitSurf = null;
            if (hitCol == null || !_sceneHasTravelators) return Vector2.zero;
            Travelator trv;
            GetColliderRole(hitCol, out trv);
            if (trv == null) return Vector2.zero;
            hitSurf = trv;
            IMovingSurface refPrev = object.ReferenceEquals(trv, curSurf) ? prevSurf : curSurf;
            try
            {
                Vector3 v = trv.CalculateVelocityAtPoint(new Vector3(pt.x, hitY, pt.z), refPrev);
                if (v.x * v.x + v.z * v.z > 0.01f)
                    return new Vector2(v.x, v.z);
            }
            catch { }
            return Vector2.zero;
        }

        /// <summary>
        /// Samples exact travelator velocity at `pt` using the active SurfaceMovable chain (`curSurf`, `prevSurf`),
        /// matching SurfaceMovable.Update() -> Travelator.CalculateVelocityAtPoint() 1:1 across 90-deg bends.
        /// </summary>
        internal static Vector2 ProbeTravelatorVelWithPrev(Vector3 pt, float refY, IMovingSurface curSurf, IMovingSurface prevSurf,
            int landscapeMask, out IMovingSurface hitSurf, out float hitY)
        {
            hitSurf = null;
            hitY = refY;
            if (!_sceneHasTravelators && curSurf == null && prevSurf == null) return Vector2.zero;
            Collider hitCol;
            if (!HasExactFloorPointWithCol(pt, refY, landscapeMask, out hitY, out hitCol) || hitCol == null)
                return Vector2.zero;
            return EvalTravelatorOnCol(hitCol, pt, hitY, curSurf, prevSurf, out hitSurf);
        }

        public static bool HasSolidObstacleAtPublic(Vector3 pt, float refY, int obstacleMask)
        {
            return HasSolidObstacleAt(pt, refY, obstacleMask);
        }

    }
}
