using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Centralized per-scene caches, structs, unified realtime scan timers, station/lift/motion/host/chef registries, and the single authoritative InvalidateSceneCache().
    /// </summary>
    public static partial class StateExtractor
    {
        private static GameObject[] _players = new GameObject[0];
        private static float _nextPlayerScan;
        private static GridManager _grid;
        private static float _nextGridScan;
        private static ServerCookingHandler[] _cookers = new ServerCookingHandler[0];
        private static float _nextCookerScan;
        private static ServerMixingHandler[] _mixers = new ServerMixingHandler[0];
        private static float _nextMixerScan;
        private static ServerWashingStation[] _sinks = new ServerWashingStation[0];
        private static float _nextSinkScan;
        private static PhysicalAttachment[] _items = new PhysicalAttachment[0];
        private static float _nextItemScan;
        private static int _seq;
        private static string _stationsJson = "{}";
        private static float _nextStationScan;
        private static string _levelInfoJson = "{}";
        private static float _nextLevelInfoScan;
        private static System.Collections.Generic.HashSet<int> _heldIds = new System.Collections.Generic.HashSet<int>();
        private static string _cachedScene = "";

        // v4 zero-GC dynamic scene registries & PhysX NonAlloc scratch buffers
        private struct CachedStationInfo
        {
            public GameObject Go;
            public int Id;
            public ClientAttachStation AttachStation;
            public ServerAttachStation ServerAttach;
            public Teleportal Portal;
            public ServerConveyorStation Conveyor;
            public Terminal TerminalComp;
            public CookingStation CookerComp;
            public ServerCookingStation ServerCooker;
            public ServerMixingStation ServerMixer;
            public bool IsMixingStation;
            public bool IsSwitch;
            public bool IsCannon;
            public string Kind;
            public string Spawns;
            public bool Choppable;
            public bool Throwable;
            public bool IsPrep;
            public bool IsCookablePrep;
            public string CookerType;
            public bool IsDrying;
            public bool IsFlammable;
            public bool AcceptsPlayer;
            public bool AcceptsItem;
            public bool IsDyn;
            public bool IsLift;
            public Collider LiftCol;
        }
        private struct CachedPlatformInfo
        {
            public GameObject Go;
            public int Id;
            public string Name;
            public bool IsRotation;
            public Vector3 InitPos;
            public float InitRotY;
            public Collider[] FloorCols;
        }
        private static readonly System.Collections.Generic.List<CachedStationInfo> _v4Stations = new System.Collections.Generic.List<CachedStationInfo>(128);
        private static readonly System.Collections.Generic.Dictionary<int, Vector3> _v4StationInitPos = new System.Collections.Generic.Dictionary<int, Vector3>(128);
        private static readonly System.Collections.Generic.Dictionary<int, Vector3> _v4StationPrevPos = new System.Collections.Generic.Dictionary<int, Vector3>(128);
        private static readonly System.Collections.Generic.Dictionary<int, Vector2> _v4StationVel = new System.Collections.Generic.Dictionary<int, Vector2>(64);
        private static readonly System.Collections.Generic.Dictionary<int, float> _v4StationVy = new System.Collections.Generic.Dictionary<int, float>(64);
        private static readonly System.Collections.Generic.HashSet<int> _v4StationDynNow = new System.Collections.Generic.HashSet<int>();
        private static float _v4MotionPrevTime = -1f;
        // Pure-physics automatic vertical elevator & sinking-floor registry (station-less ground-layer slabs)
        private struct LiftCandMeta
        {
            public Collider Col;
            public int Id;
            public bool IsStationKitchenFloor;
            public bool CompactLift;
            public bool SinkingPad;
        }
        private struct CachedPlayerComps
        {
            public int Id;
            public Rigidbody Rb;
            public PlayerControls Pc;
            public ServerPlayerAttachmentCarrier Sac;
            public IPlayerCarrier Carrier;
            public int SignX;
            public int SignY;
        }
        private static readonly CachedPlayerComps[] _playerComps = new CachedPlayerComps[2];
        private static readonly System.Collections.Generic.List<Collider> _v4LiftCandCols = new System.Collections.Generic.List<Collider>(64);
        private static readonly System.Collections.Generic.List<LiftCandMeta> _v4LiftCandMeta = new System.Collections.Generic.List<LiftCandMeta>(64);
        private static readonly System.Collections.Generic.Dictionary<int, float> _v4LiftMinY = new System.Collections.Generic.Dictionary<int, float>(64);
        private static readonly System.Collections.Generic.Dictionary<int, float> _v4LiftMaxY = new System.Collections.Generic.Dictionary<int, float>(64);
        private static readonly System.Collections.Generic.Dictionary<int, float> _v4LiftRestMaxY = new System.Collections.Generic.Dictionary<int, float>(64);
        private static readonly System.Collections.Generic.Dictionary<int, float> _v4LiftStillTimer = new System.Collections.Generic.Dictionary<int, float>(64);
        private static readonly System.Collections.Generic.Dictionary<int, float> _v4LiftPrevY = new System.Collections.Generic.Dictionary<int, float>(64);
        private static readonly System.Collections.Generic.Dictionary<int, Vector2> _v4LiftInitXZ = new System.Collections.Generic.Dictionary<int, Vector2>(64);
        private static readonly System.Collections.Generic.Dictionary<int, Vector2> _v4LiftPrevXZ = new System.Collections.Generic.Dictionary<int, Vector2>(64);
        private static readonly System.Collections.Generic.Dictionary<int, Vector2> _dynColVelXZ = new System.Collections.Generic.Dictionary<int, Vector2>(16);
        private static float _v4LiftPrevTime = -1f;
        private static readonly System.Collections.Generic.Dictionary<int, Collider> _v4LiftColById = new System.Collections.Generic.Dictionary<int, Collider>(8);
        private static readonly System.Collections.Generic.HashSet<int> _v4LiftIds = new System.Collections.Generic.HashSet<int>();
        private static readonly System.Collections.Generic.HashSet<int> _v4SinkingColIds = new System.Collections.Generic.HashSet<int>();
        // Monotonic per-episode geometric reachability high-water marks (pure geometry, independent of held items)
        private static readonly System.Collections.Generic.HashSet<int> _everReachCore0 = new System.Collections.Generic.HashSet<int>();
        private static readonly System.Collections.Generic.HashSet<int> _everReachCore1 = new System.Collections.Generic.HashSet<int>();
        private static readonly System.Collections.Generic.HashSet<int> _everReachCoreUnion = new System.Collections.Generic.HashSet<int>();
        private static int _everReachBothCount = 0;
        private static readonly System.Collections.Generic.List<CachedPlatformInfo> _v4Platforms = new System.Collections.Generic.List<CachedPlatformInfo>(16);
        private static readonly System.Collections.Generic.Dictionary<int, int> _v4PlatformColToId = new System.Collections.Generic.Dictionary<int, int>(64);
        private static readonly System.Collections.Generic.Dictionary<int, int> _v4PlatformRootToId = new System.Collections.Generic.Dictionary<int, int>(8);
        private static readonly System.Collections.Generic.Dictionary<int, int> _itemHostIdx = new System.Collections.Generic.Dictionary<int, int>(64);
        private static readonly System.Collections.Generic.HashSet<int> _knownItemIds = new System.Collections.Generic.HashSet<int>();
        private static readonly System.Collections.Generic.Dictionary<int, GameObject> _objById = new System.Collections.Generic.Dictionary<int, GameObject>(256);
        private static readonly System.Collections.Generic.HashSet<int> _onFireIds = new System.Collections.Generic.HashSet<int>();
        private static readonly System.Collections.Generic.List<ServerFlammable> _liveFires = new System.Collections.Generic.List<ServerFlammable>(32);
        private static readonly ServerPlayerAttachmentCarrier[] _chefCarriers = new ServerPlayerAttachmentCarrier[2];
        private static readonly GameObject[] _chefHeldObjs = new GameObject[2];
        private static readonly bool[] _chefCanThrow = new bool[2];
        private static float _nextV4StationScan = 0f;
        private static string _v4StationScene = "";
        private static bool _sceneHasTravelators = false;
        public static bool SceneHasTravelators { get { return _sceneHasTravelators; } }


        private struct CachedItemComps
        {
            public string CleanName;
            public string Kind;
            public string OrderNodeName;
            public bool IsPrep;
            public bool IsCookPrep;
            public bool HasContents;
            public ServerThrowableItem ThrowableItem;
            public ServerPlate ServerPlate;
            public CleanPlateStack CleanStack;
            public DirtyPlateStack DirtyStack;
            public ServerStack ServerStack;
            public ServerCookingHandler CookHandler;
            public ServerMixingHandler MixHandler;
            public ServerFlammable Flammable;
            public ClientPlateStackBase PlateStackBase;
            public ClientWorkableItem ClientWorkable;
            public ServerWorkableItem ServerWorkable;
            public WorkableItem WorkableItem;
            public IHandleCatch Catcher;
        }
        private static readonly System.Collections.Generic.Dictionary<int, CachedItemComps> _itemCompCache =
            new System.Collections.Generic.Dictionary<int, CachedItemComps>(128);
        // Lowest walkable reference height of the current scene (min station y), refreshed with the station cache.
        // Used to detect chefs that fell into a chasm / are waiting for respawn far below the kitchen floor.
        private static float _sceneMinFloorY = float.NaN;
        // Per-scene Collider InstanceID role cache: avoids repeated GetComponentInParent calls in ProbeCellFast!
        // bit0=isRespawn, bit1=ignoreAsFloor, bit2=ignoreAsObstacle, bit3=hasTravelator
        private static readonly System.Collections.Generic.Dictionary<int, byte> _colRoleCache =
            new System.Collections.Generic.Dictionary<int, byte>(512);
        private static readonly System.Collections.Generic.Dictionary<int, Travelator> _colTravCache =
            new System.Collections.Generic.Dictionary<int, Travelator>(32);
        // Zero-GC animated moving-floor (GridManager) world velocity tracking for Galilean cliff prediction
        private static readonly System.Collections.Generic.Dictionary<int, int> _colGridIdCache =
            new System.Collections.Generic.Dictionary<int, int>(512);
        private static readonly System.Collections.Generic.Dictionary<int, Vector3> _dynGridPrevPos =
            new System.Collections.Generic.Dictionary<int, Vector3>(16);
        private static readonly System.Collections.Generic.Dictionary<int, Vector2> _dynGridVel =
            new System.Collections.Generic.Dictionary<int, Vector2>(16);
        private static float _dynGridPrevTime = -1f;

        public static float LastCollectMs;



        public static void InvalidateSceneCache()
        {
            _cachedScene = "";
            _v4StationScene = "";
            _cachedMaskScene = "";
            _nextV4StationScan = 0f;
            _nextPlayerScan = 0f;
            _nextGridScan = 0f;
            _nextStationScan = 0f;
            _nextLevelInfoScan = 0f;
            _nextCookerScan = 0f;
            _nextMixerScan = 0f;
            _nextSinkScan = 0f;
            _nextItemScan = 0f;
            _players = new GameObject[0];
            _grid = null;
            _sinks = null;
            _sceneHasTravelators = false;
            _v4Stations.Clear();
            _v4StationInitPos.Clear();
            _v4StationPrevPos.Clear();
            _v4StationVel.Clear();
            _v4StationVy.Clear();
            _v4StationDynNow.Clear();
            _v4MotionPrevTime = -1f;
            _v4LiftCandCols.Clear();
            _v4LiftCandMeta.Clear();
            _playerComps[0] = new CachedPlayerComps();
            _playerComps[1] = new CachedPlayerComps();
            _v4LiftMinY.Clear();
            _v4LiftMaxY.Clear();
            _v4LiftRestMaxY.Clear();
            _v4LiftStillTimer.Clear();
            _v4LiftPrevY.Clear();
            _v4LiftInitXZ.Clear();
            _v4LiftPrevXZ.Clear();
            _dynColVelXZ.Clear();
            _v4LiftPrevTime = -1f;
            _v4LiftColById.Clear();
            _v4LiftIds.Clear();
            _v4SinkingColIds.Clear();
            _everReachCore0.Clear();
            _everReachCore1.Clear();
            _everReachCoreUnion.Clear();
            _everReachBothCount = 0;
            _v4Platforms.Clear();
            _v4PlatformColToId.Clear();
            _v4PlatformRootToId.Clear();
            _itemHostIdx.Clear();
            _knownItemIds.Clear();
            _objById.Clear();
            _onFireIds.Clear();
            _liveFires.Clear();
            _colRoleCache.Clear();
            _colTravCache.Clear();
            _colGridIdCache.Clear();
            _dynGridPrevPos.Clear();
            _dynGridVel.Clear();
            _dynGridPrevTime = -1f;
            _itemCompCache.Clear();
            _hazardCols.Clear();
            _hazardBounds.Clear();
            _hazardBoundsFrame = -1;
            _cachedHazardMask = 0;
            _sceneMinFloorY = float.NaN;
            _reachValid = false;
            _reachCells[0].Clear();
            _reachCells[1].Clear();
            _reachFirstPortal[0].Clear();
            _reachFirstPortal[1].Clear();
            _reachTrav[0].Clear();
            _reachTrav[1].Clear();
            _probeCache.Clear();
            _probeTravCache.Clear();
        }

        public static bool TryGetNearestPilotedPlatform(Vector3 chefPos, out GameObject platGo, out Vector3 platPos, out float platRotY)
        {
            platGo = null;
            platPos = Vector3.zero;
            platRotY = 0f;
            float bestD2 = 3.5f * 3.5f;
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null || st.TerminalComp == null || st.TerminalComp.m_pilotableObject == null) continue;
                Vector3 d = st.Go.transform.position - chefPos;
                d.y = 0f;
                float d2 = d.sqrMagnitude;
                if (d2 < bestD2)
                {
                    bestD2 = d2;
                    platGo = st.TerminalComp.m_pilotableObject.gameObject;
                }
            }
            if (platGo == null && _v4Platforms.Count > 0)
            {
                float bestP2 = 1e9f;
                for (int i = 0; i < _v4Platforms.Count; i++)
                {
                    GameObject g = _v4Platforms[i].Go;
                    if (g == null || !g.activeInHierarchy) continue;
                    Vector3 d = g.transform.position - chefPos;
                    d.y = 0f;
                    if (d.sqrMagnitude < bestP2) { bestP2 = d.sqrMagnitude; platGo = g; }
                }
            }
            if (platGo != null)
            {
                platPos = platGo.transform.position;
                platRotY = platGo.transform.eulerAngles.y;
                return true;
            }
            return false;
        }



        public static GameObject TryGetObjectById(int id)
        {
            GameObject go;
            if (_objById.TryGetValue(id, out go) && go != null) return go;
            return null;
        }

        public static GameObject[] GetPlayersCached(bool forceRescan)
        {
            if (forceRescan || _players == null || _players.Length < 2 || _players[0] == null || _players[1] == null)
            {
                _nextPlayerScan = Time.realtimeSinceStartup + 1.0f;
                try { _players = GameObject.FindGameObjectsWithTag("Player"); }
                catch { _players = new GameObject[0]; }
                Array.Sort(_players, delegate (GameObject a, GameObject b)
                {
                    return string.CompareOrdinal(a.name, b.name);
                });
                _playerComps[0] = new CachedPlayerComps();
                _playerComps[1] = new CachedPlayerComps();
            }
            return _players;
        }

        private static CachedPlayerComps GetCachedPlayerComps(int pi, GameObject go)
        {
            int id = go.GetInstanceID();
            if (pi >= 0 && pi < 2 && _playerComps[pi].Id == id)
                return _playerComps[pi];
            CachedPlayerComps c = new CachedPlayerComps();
            c.Id = id;
            c.Rb = go.GetComponent<Rigidbody>();
            c.Pc = go.GetComponent<PlayerControls>();
            c.Sac = go.GetComponent<ServerPlayerAttachmentCarrier>();
            if (c.Sac == null)
            {
                try { c.Carrier = (IPlayerCarrier)go.GetComponent(typeof(IPlayerCarrier)); } catch { }
            }
            c.SignX = 1;
            c.SignY = 1;
            if (c.Pc != null)
            {
                object mov = GetField(c.Pc, "m_movement");
                if (mov != null)
                {
                    object ix = GetField(mov, "XAxisAllignment");
                    object iy = GetField(mov, "YAxisAllignment");
                    if (ix != null && (int)ix != 0) c.SignX = -1;
                    if (iy != null && (int)iy != 0) c.SignY = -1;
                }
            }
            if (pi >= 0 && pi < 2) _playerComps[pi] = c;
            return c;
        }



        private static CachedItemComps GetCachedItemComps(GameObject go)
        {
            int iid = go.GetInstanceID();
            CachedItemComps ci;
            if (_itemCompCache.TryGetValue(iid, out ci)) return ci;
            ci = new CachedItemComps();
            ci.CleanName = CleanName(go.name);
            Plate plate = go.GetComponent<Plate>();
            ci.ServerPlate = go.GetComponent<ServerPlate>();
            ci.CleanStack = go.GetComponent<CleanPlateStack>();
            ci.DirtyStack = go.GetComponent<DirtyPlateStack>();
            ci.ServerStack = go.GetComponent<ServerStack>();
            ci.IsPrep = go.GetComponent<PreparationContainer>() != null;
            ci.IsCookPrep = go.GetComponent<CookablePreparationContainer>() != null;
            bool hasCookCont = go.GetComponent<CookableContainer>() != null;
            bool hasMixCont = go.GetComponent<MixableContainer>() != null;
            ci.HasContents = (plate != null || hasCookCont || hasMixCont || ci.IsPrep);
            if (ci.DirtyStack != null) ci.Kind = "dirty_plate_stack";
            else if (ci.CleanStack != null) ci.Kind = "clean_plate_stack";
            else if (plate != null) ci.Kind = "plate";
            else if (hasCookCont || hasMixCont) ci.Kind = "utensil";
            else if (go.GetComponent<CarryableItem>() != null) ci.Kind = "carryable";
            else ci.Kind = "object";
            ci.OrderNodeName = GetOrderNodeName(go);
            ci.ThrowableItem = go.GetComponent<ServerThrowableItem>();
            ci.CookHandler = go.GetComponent<ServerCookingHandler>();
            ci.MixHandler = go.GetComponent<ServerMixingHandler>();
            ci.Flammable = go.GetComponent<ServerFlammable>();
            ci.PlateStackBase = go.GetComponent<ClientPlateStackBase>();
            ci.ClientWorkable = go.GetComponent<ClientWorkableItem>();
            ci.ServerWorkable = go.GetComponent<ServerWorkableItem>();
            ci.WorkableItem = go.GetComponent<WorkableItem>();
            try { ci.Catcher = go.RequestInterface<IHandleCatch>(); } catch { ci.Catcher = null; }
            _itemCompCache[iid] = ci;
            return ci;
        }



        private static void EnsureV4StationsCache(string curScene, bool forceScan)
        {
            if (forceScan || curScene != _v4StationScene || Time.realtimeSinceStartup >= _nextV4StationScan)
            {
                RebuildV4StationsCache(curScene);
            }
        }

        public static bool IsLiftId(int id)
        {
            return _v4LiftIds.Contains(id);
        }

        public static Vector3 GetLiftSurfacePosById(int id, GameObject fallbackGo)
        {
            Collider c;
            if (_v4LiftColById.TryGetValue(id, out c) && c != null)
            {
                Bounds b = c.bounds;
                return new Vector3(b.center.x, b.max.y, b.center.z);
            }
            return fallbackGo != null ? fallbackGo.transform.position : Vector3.zero;
        }

        private static bool TryComputePlatformBoardPoint(CachedPlatformInfo pi, Vector3 refPos, out Vector3 boardPos)
        {
            boardPos = pi.Go != null ? pi.Go.transform.position : Vector3.zero;
            if (pi.Go == null || !pi.Go.activeInHierarchy) return false;
            int lm, om;
            GetPhysicsMasks(out lm, out om);
            bool found = false;
            float bestScore = 1e9f;
            Collider[] cols = pi.FloorCols;
            if (cols != null && cols.Length > 0)
            {
                for (int ci = 0; ci < cols.Length; ci++)
                {
                    Collider fc = cols[ci];
                    if (fc == null || !fc.enabled || fc.isTrigger || fc.gameObject == null || !fc.gameObject.activeInHierarchy) continue;
                    Bounds b = fc.bounds;
                    if (b.size.x < 0.45f || b.size.z < 0.45f) continue;
                    float dx = Mathf.Min(0.30f * b.size.x, Mathf.Max(0f, b.size.x * 0.5f - 0.55f));
                    float dz = Mathf.Min(0.30f * b.size.z, Mathf.Max(0f, b.size.z * 0.5f - 0.55f));
                    float topY = b.max.y;
                    bool compactRaft = (b.size.x <= 3.6f && b.size.z <= 3.6f);
                    // Sample slab center + 4 safely inset interior points (zero edge-lip boarding!)
                    for (int s = 0; s < 5; s++)
                    {
                        float ox = (s == 1 || s == 3) ? dx : ((s == 2 || s == 4) ? -dx : 0f);
                        float oz = (s == 1 || s == 2) ? dz : ((s == 3 || s == 4) ? -dz : 0f);
                        Vector3 cand = new Vector3(b.center.x + ox, topY, b.center.z + oz);
                        float fy;
                        if (!TryGetFloorY(cand, topY + 0.50f, lm, out fy)) continue;
                        if (Mathf.Abs(fy - topY) > 0.65f) continue;
                        if (HasSolidObstacleAtPublic(cand, fy, om)) continue;
                        Vector3 exactPt = new Vector3(cand.x, fy, cand.z);
                        // On compact rafts (e.g. 2.4x2.4m MovingPlatform2 rafts), strictly prefer the interior
                        // slab center (s==0) whenever unobstructed; on large platforms, prefer nearest safe inset spot.
                        float d2 = (exactPt.x - refPos.x) * (exactPt.x - refPos.x) + (exactPt.z - refPos.z) * (exactPt.z - refPos.z);
                        float score = d2 + (s == 0 ? 0f : (compactRaft ? 100f : 0.25f));
                        if (score < bestScore)
                        {
                            bestScore = score;
                            boardPos = exactPt;
                            found = true;
                        }
                    }
                }
            }
            return found;
        }

        public static Vector3 GetPilotPlatformBoardPos(int platId, Vector3 refPos, GameObject fallbackGo)
        {
            for (int i = 0; i < _v4Platforms.Count; i++)
            {
                if (_v4Platforms[i].Id == platId)
                {
                    Vector3 bp;
                    if (TryComputePlatformBoardPoint(_v4Platforms[i], refPos, out bp))
                        return bp;
                    break;
                }
            }
            return fallbackGo != null ? fallbackGo.transform.position : Vector3.zero;
        }

        private static bool HasStationsAtBothElevations(float minY, float maxY)
        {
            if (maxY - minY < 1.20f) return false;
            float midY = 0.5f * (minY + maxY);
            bool hasLow = false, hasHigh = false;
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.IsLift || st.Go == null || !st.Go.activeInHierarchy) continue;
                float sy = st.Go.transform.position.y;
                if (Mathf.Abs(sy - minY) <= 0.85f && sy <= midY - 0.25f) hasLow = true;
                if (Mathf.Abs(sy - maxY) <= 0.85f && sy >= midY + 0.25f) hasHigh = true;
                if (hasLow && hasHigh) return true;
            }
            return false;
        }

        internal static void UpdateAutomaticLiftTracking()
        {
            float nowT = Time.time;
            float dtLift = (_v4LiftPrevTime >= 0f) ? (nowT - _v4LiftPrevTime) : 0f;
            if (_v4LiftPrevTime >= 0f && dtLift <= 1e-3f)
            {
                return;
            }
            bool hasDt = (dtLift > 1e-3f && dtLift < 5.0f);
            _v4LiftPrevTime = nowT;
            UpdateDynamicGridVelocities(nowT);
            _v4SinkingColIds.Clear();
            _dynColVelXZ.Clear();
            for (int i = 0; i < _v4LiftCandMeta.Count; i++)
            {
                LiftCandMeta meta = _v4LiftCandMeta[i];
                Collider col = meta.Col;
                if (col == null || !col.enabled || col.gameObject == null || !col.gameObject.activeInHierarchy) continue;
                int id = meta.Id;
                Bounds b = col.bounds;
                float topY = b.max.y;
                Vector2 curXZ = new Vector2(b.center.x, b.center.z);
                float prevY;
                float vy = 0f;
                if (hasDt && _v4LiftPrevY.TryGetValue(id, out prevY))
                {
                    vy = (topY - prevY) / dtLift;
                }
                Vector2 prevXZ;
                if (hasDt && _v4LiftPrevXZ.TryGetValue(id, out prevXZ))
                {
                    float vx = Mathf.Clamp((curXZ.x - prevXZ.x) / dtLift, -12f, 12f);
                    float vz = Mathf.Clamp((curXZ.y - prevXZ.y) / dtLift, -12f, 12f);
                    if (vx * vx + vz * vz > 0.04f)
                    {
                        _dynColVelXZ[id] = new Vector2(vx, vz);
                    }
                }
                if (hasDt || !_v4LiftPrevY.ContainsKey(id))
                {
                    _v4LiftPrevY[id] = topY;
                    _v4LiftPrevXZ[id] = curXZ;
                }
                float minY, maxY, restMaxY;
                if (!_v4LiftMinY.TryGetValue(id, out minY)) { minY = topY; _v4LiftMinY[id] = topY; }
                if (!_v4LiftMaxY.TryGetValue(id, out maxY)) { maxY = topY; _v4LiftMaxY[id] = topY; }
                if (!_v4LiftRestMaxY.TryGetValue(id, out restMaxY)) { restMaxY = topY; _v4LiftRestMaxY[id] = topY; }
                if (topY < minY) { minY = topY; _v4LiftMinY[id] = minY; }
                if (topY > maxY) { maxY = topY; _v4LiftMaxY[id] = maxY; }
                // Track settled resting ceiling (|vy| < 0.08 m/s for >= 0.40s) so transient EaseOutBack
                // spring overshoots (+0.17m on retracting staircases like s_wizard_5_5 / s_wizard_school_3_4)
                // NEVER permanently poison stationary resting floors as sinking!
                float stillT;
                _v4LiftStillTimer.TryGetValue(id, out stillT);
                if (hasDt)
                {
                    if (Mathf.Abs(vy) < 0.08f)
                    {
                        stillT += dtLift;
                        if (stillT >= 0.40f && topY > restMaxY)
                        {
                            restMaxY = topY;
                            _v4LiftRestMaxY[id] = restMaxY;
                        }
                    }
                    else
                    {
                        stillT = 0f;
                    }
                    _v4LiftStillTimer[id] = stillT;
                }

                bool plungedVoid = (!float.IsNaN(_sceneMinFloorY) && minY < _sceneMinFloorY - 1.5f);
                if (_v4LiftIds.Contains(id))
                {
                    if (plungedVoid)
                    {
                        _v4LiftIds.Remove(id);
                        _v4LiftColById.Remove(id);
                        for (int k = _v4Stations.Count - 1; k >= 0; k--)
                        {
                            if (_v4Stations[k].IsLift && _v4Stations[k].Id == id)
                                _v4Stations.RemoveAt(k);
                        }
                    }
                    else
                    {
                        continue;
                    }
                }
                float spanY = maxY - minY;

                // Pure-physics distinction:
                //   - Station-carrying balloons/rafts (`isStationKitchenFloor`, e.g. s_balloon_6_4 / s_rapids_2_1)
                //     gently bob ~0.05-0.25m and are NEVER sinking hazards.
                //   - Station-less pads/bridges (`!isStationKitchenFloor && sinkingPad && !driftedHoriz`) that either
                //     drop >= 0.14m below their settled resting elevation (`restMaxY`) OR actively plunge
                //     (`vy < -0.15 m/s` & `topY < restMaxY - 0.05f`) into empty void (no stations at lower elevation,
                //     e.g. s_space_6_2 disappearing stepping-stones/cross-bridges and retracting staircases while dropping)
                //     are flagged cleanly without false-triggering on settled EaseOutBack overshoot!
                Vector2 initXZ;
                bool driftedHoriz = _v4LiftInitXZ.TryGetValue(id, out initXZ) &&
                    ((b.center.x - initXZ.x) * (b.center.x - initXZ.x) + (b.center.z - initXZ.y) * (b.center.z - initXZ.y) > 1.0f);
                if (driftedHoriz) continue;
                bool isStationKitchenFloor = meta.IsStationKitchenFloor;
                bool compactLift = meta.CompactLift;
                bool sinkingPad = meta.SinkingPad;
                // Station-less pads (e.g. disappearing bridges) flag on the first small drop;
                // station-carrying floating platforms bob slowly (~0.05-0.25m) so only flag them
                // when genuinely plunging (>=0.35m below rest or fast downward drop vy < -0.35 m/s).
                bool isSinkingNow = isStationKitchenFloor
                    ? ((topY < restMaxY - 0.35f) || (topY < restMaxY - 0.08f && vy < -0.35f))
                    : ((topY < restMaxY - 0.14f) || (topY < restMaxY - 0.012f && vy < -0.08f));

                if (spanY < 0.55f)
                {
                    if (sinkingPad && !HasStationsAtBothElevations(minY, maxY) && isSinkingNow)
                    {
                        _v4SinkingColIds.Add(id);
                    }
                    continue;
                }

                bool bothElev = !isStationKitchenFloor && compactLift && !plungedVoid &&
                    (spanY >= 1.20f && spanY <= 6.5f) && HasStationsAtBothElevations(minY, maxY);
                if (!bothElev)
                {
                    if (sinkingPad && isSinkingNow)
                    {
                        _v4SinkingColIds.Add(id);
                    }
                    continue;
                }

                // Deduplicate multi-collider lifts sharing the same shaft (within 2.6m XZ)
                bool dup = false;
                for (int k = 0; k < _v4Stations.Count; k++)
                {
                    if (_v4Stations[k].IsLift && _v4Stations[k].LiftCol != null)
                    {
                        Bounds ob = _v4Stations[k].LiftCol.bounds;
                        float dx = b.center.x - ob.center.x;
                        float dz = b.center.z - ob.center.z;
                        if (dx * dx + dz * dz < 2.6f * 2.6f) { dup = true; break; }
                    }
                }
                if (dup) continue;

                _v4LiftIds.Add(id);
                _v4LiftColById[id] = col;
                CachedStationInfo li = new CachedStationInfo();
                li.Go = col.gameObject;
                li.Id = id;
                li.Kind = "switch_portal";
                li.Spawns = "";
                li.CookerType = "";
                li.AcceptsPlayer = true;
                li.AcceptsItem = false;
                li.IsDyn = true;
                li.IsLift = true;
                li.LiftCol = col;
                _v4Stations.Add(li);
                Vector3 lp = new Vector3(b.center.x, topY, b.center.z);
                if (!_v4StationInitPos.ContainsKey(id)) _v4StationInitPos[id] = lp;
            }
        }

        private static void RefreshStationMotion(bool sceneChanged)
        {
            UpdateAutomaticLiftTracking();
            float nowT = Time.time;
            float dt = (!sceneChanged && _v4MotionPrevTime >= 0f) ? (nowT - _v4MotionPrevTime) : 0f;
            if (sceneChanged)
            {
                _v4StationPrevPos.Clear();
                _v4StationVel.Clear();
                _v4StationVy.Clear();
                _v4MotionPrevTime = nowT;
            }
            bool updateVel = (!sceneChanged && dt > 1e-3f && dt < 5.0f);
            if (updateVel)
            {
                _v4MotionPrevTime = nowT;
                _v4StationVel.Clear();
                _v4StationVy.Clear();
            }
            else if (dt >= 5.0f || _v4MotionPrevTime < 0f)
            {
                _v4MotionPrevTime = nowT;
                _v4StationVel.Clear();
                _v4StationVy.Clear();
            }
            _v4StationDynNow.Clear();
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null || !st.Go.activeInHierarchy) continue;
                Vector3 pos = (st.IsLift && st.LiftCol != null)
                    ? new Vector3(st.LiftCol.bounds.center.x, st.LiftCol.bounds.max.y, st.LiftCol.bounds.center.z)
                    : ((st.Portal != null && st.Portal.m_teleportPoint != null)
                        ? st.Portal.m_teleportPoint.position
                        : st.Go.transform.position);
                bool dynNow = st.IsDyn;
                Vector3 ipos;
                if (!dynNow && _v4StationInitPos.TryGetValue(st.Id, out ipos) && (pos - ipos).sqrMagnitude > 0.04f)
                {
                    dynNow = true;
                }
                Vector3 ppos;
                if (updateVel && _v4StationPrevPos.TryGetValue(st.Id, out ppos))
                {
                    float vx = Mathf.Clamp((pos.x - ppos.x) / dt, -10f, 10f);
                    float vy = Mathf.Clamp((pos.y - ppos.y) / dt, -10f, 10f);
                    float vz = Mathf.Clamp((pos.z - ppos.z) / dt, -10f, 10f);
                    if (vx * vx + vy * vy + vz * vz > 0.0025f)
                    {
                        dynNow = true;
                    }
                    if (dynNow)
                    {
                        _v4StationVel[st.Id] = new Vector2(vx, vz);
                        _v4StationVy[st.Id] = vy;
                    }
                }
                else if (!updateVel && (_v4StationVel.ContainsKey(st.Id) || _v4StationVy.ContainsKey(st.Id)))
                {
                    dynNow = true;
                }
                if (dynNow)
                {
                    _v4StationDynNow.Add(st.Id);
                }
                if (sceneChanged || updateVel || !_v4StationPrevPos.ContainsKey(st.Id))
                {
                    _v4StationPrevPos[st.Id] = pos;
                }
            }
        }



        private static bool StationHasItem(CachedStationInfo st)
        {
            if (st.ServerAttach != null)
            {
                try { return st.ServerAttach.HasItem(); } catch { }
            }
            if (st.AttachStation != null)
            {
                try { return st.AttachStation.HasItem(); } catch { }
            }
            return false;
        }

        private static void RefreshItemHostMap()
        {
            _itemHostIdx.Clear();
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                GameObject it = null;
                ServerAttachStation sas = _v4Stations[i].ServerAttach;
                if (sas != null)
                {
                    try { it = sas.InspectItem(); } catch { }
                }
                if (it == null)
                {
                    ClientAttachStation cas = _v4Stations[i].AttachStation;
                    if (cas != null)
                    {
                        try { it = cas.InspectItem(); } catch { }
                    }
                }
                if (it != null)
                {
                    _itemHostIdx[it.GetInstanceID()] = i;
                }
            }
        }



        private static void RefreshChefStatesAndFires()
        {
            for (int pi = 0; pi < 2; pi++)
            {
                _chefCarriers[pi] = null;
                _chefHeldObjs[pi] = null;
                _chefCanThrow[pi] = false;
                if (_players != null && pi < _players.Length && _players[pi] != null)
                {
                    ServerPlayerAttachmentCarrier sac = GetCachedPlayerComps(pi, _players[pi]).Sac;
                    _chefCarriers[pi] = sac;
                    if (sac != null)
                    {
                        try
                        {
                            GameObject h = sac.InspectCarriedItem();
                            _chefHeldObjs[pi] = h;
                            _chefCanThrow[pi] = CanObjectBeThrown(h);
                        }
                        catch { }
                    }
                }
            }

            _onFireIds.Clear();
            _liveFires.Clear();
            try
            {
                foreach (ServerFlammable f in ServerFlammable.GetAllOnFire())
                {
                    if (f != null && f.gameObject != null && f.OnFire())
                    {
                        _liveFires.Add(f);
                        _onFireIds.Add(f.gameObject.GetInstanceID());
                    }
                }
            }
            catch { }
        }



        private static void RebuildV4StationsCache(string curScene)
        {
            bool newScene = (curScene != _v4StationScene);
            _v4StationScene = curScene;
            _nextV4StationScan = Time.realtimeSinceStartup + 15.0f;
            if (newScene || _cachedHazardMask == 0)
            {
                ScanHazardColliders();
            }
            _v4Stations.Clear();
            if (newScene)
            {
                _v4StationInitPos.Clear();
                _v4StationPrevPos.Clear();
                _v4StationVel.Clear();
                _v4StationVy.Clear();
                _v4StationDynNow.Clear();
                _v4MotionPrevTime = -1f;
                _v4Platforms.Clear();
            _v4PlatformColToId.Clear();
            _v4PlatformRootToId.Clear();
                _v4LiftCandCols.Clear();
                _v4LiftCandMeta.Clear();
                _v4LiftMinY.Clear();
                _v4LiftMaxY.Clear();
                _v4LiftRestMaxY.Clear();
                _v4LiftStillTimer.Clear();
                _v4LiftPrevY.Clear();
                _v4LiftInitXZ.Clear();
                _v4LiftPrevXZ.Clear();
                _dynColVelXZ.Clear();
                _v4LiftPrevTime = -1f;
                _v4LiftColById.Clear();
                _v4LiftIds.Clear();
                _v4SinkingColIds.Clear();
                _colGridIdCache.Clear();
                _dynGridPrevPos.Clear();
                _dynGridVel.Clear();
                _dynGridPrevTime = -1f;
                _everReachCore0.Clear();
                _everReachCore1.Clear();
                _everReachCoreUnion.Clear();
                _everReachBothCount = 0;
            }

            System.Collections.Generic.HashSet<int> dryingIds = new System.Collections.Generic.HashSet<int>();
            try
            {
                WashingStation[] allWs = UnityEngine.Object.FindObjectsOfType<WashingStation>();
                for (int i = 0; i < allWs.Length; i++)
                {
                    if (allWs[i] != null && allWs[i].m_dryingStation != null)
                        dryingIds.Add(allWs[i].m_dryingStation.gameObject.GetInstanceID());
                }
            }
            catch { }

            System.Collections.Generic.HashSet<int> addedIds = new System.Collections.Generic.HashSet<int>();
            ClientAttachStation[] stations = null;
            try { stations = UnityEngine.Object.FindObjectsOfType<ClientAttachStation>(); } catch { }
            if (stations != null)
            {
                for (int i = 0; i < stations.Length; i++)
                {
                    ClientAttachStation st = stations[i];
                    if (st == null) continue;
                    GameObject go = st.gameObject;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;

                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.AttachStation = st;
                    info.ServerAttach = go.GetComponent<ServerAttachStation>();
                    info.Kind = "counter";
                    info.Spawns = "";
                    info.CookerType = "";

                    PickupItemSpawner spawner = go.GetComponent<PickupItemSpawner>();
                    if (spawner == null) spawner = go.GetComponentInChildren<PickupItemSpawner>();
                    if (spawner == null) spawner = go.GetComponentInParent<PickupItemSpawner>();
                    if (spawner != null && spawner.m_itemPrefab != null)
                    {
                        info.Kind = "crate";
                        string on = GetOrderNodeName(spawner.m_itemPrefab);
                        info.Spawns = !string.IsNullOrEmpty(on) ? on : CleanName(spawner.m_itemPrefab.name);
                        info.Choppable = spawner.m_itemPrefab.GetComponent<WorkableItem>() != null;
                        info.Throwable = spawner.m_itemPrefab.GetComponent<ThrowableItem>() != null;
                        info.IsPrep = spawner.m_itemPrefab.GetComponent<PreparationContainer>() != null;
                        info.IsCookablePrep = spawner.m_itemPrefab.GetComponent<CookablePreparationContainer>() != null;
                    }
                    else if (go.GetComponent<ClientPlateStation>() != null) info.Kind = "serving";
                    else if (go.GetComponent<ClientWashingStation>() != null) info.Kind = "washing";
                    else if (dryingIds.Contains(gid)) { info.Kind = "plate_slot"; info.IsDrying = true; }
                    else if (go.GetComponent<ClientPlateReturnStation>() != null || go.CompareTag("PlateReturn")) info.Kind = "plate_slot";
                    else if (go.GetComponent<Workstation>() != null) info.Kind = "chopping_board";
                    else if (go.GetComponent<MixingStation>() != null)
                    {
                        info.Kind = "cooker_station";
                        info.CookerType = "Mixer";
                        info.IsMixingStation = true;
                        info.ServerMixer = go.GetComponent<ServerMixingStation>();
                    }
                    else if (go.GetComponent<CookingStation>() != null)
                    {
                        info.Kind = "cooker_station";
                        info.CookerComp = go.GetComponent<CookingStation>();
                        info.ServerCooker = go.GetComponent<ServerCookingStation>();
                        info.CookerType = info.CookerComp.m_stationType.ToString();
                    }
                    else if (go.GetComponent<RubbishBin>() != null) info.Kind = "bin";
                    else if (go.GetComponent<ConveyorStation>() != null)
                    {
                        info.Kind = "conveyor";
                        info.Conveyor = go.GetComponent<ServerConveyorStation>();
                    }
                    else if (go.GetComponent<SwitchStation>() != null || IsStandaloneSwitchObject(go))
                    {
                        info.Kind = "switch_portal";
                        info.IsSwitch = true;
                    }
                    else if (go.GetComponent<Terminal>() != null)
                    {
                        info.Kind = "switch_portal";
                        info.TerminalComp = go.GetComponent<Terminal>();
                    }
                    else if (go.GetComponent<CannonSessionInteractable>() != null)
                    {
                        info.Kind = "switch_portal";
                        info.IsCannon = true;
                    }
                    else
                    {
                        MonoBehaviour[] mbs = go.GetComponents<MonoBehaviour>();
                        for (int mi = 0; mi < mbs.Length; mi++)
                        {
                            if (mbs[mi] == null) continue;
                            string tn = mbs[mi].GetType().Name;
                            if (tn.IndexOf("Switch", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                tn.IndexOf("Button", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                tn.IndexOf("Pilot", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                tn.IndexOf("Cannon", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                tn.IndexOf("Lever", StringComparison.OrdinalIgnoreCase) >= 0)
                            {
                                info.Kind = "switch_portal";
                                info.IsSwitch = true;
                                break;
                            }
                        }
                    }
                    info.IsFlammable = go.GetComponent<Flammable>() != null;
                    _v4Stations.Add(info);
                }
            }

            try
            {
                PickupItemSpawner[] allSp = UnityEngine.Object.FindObjectsOfType<PickupItemSpawner>();
                for (int i = 0; i < allSp.Length; i++)
                {
                    PickupItemSpawner sp = allSp[i];
                    if (sp == null || sp.m_itemPrefab == null) continue;
                    GameObject go = sp.gameObject;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    bool dup = false;
                    Vector3 p = go.transform.position;
                    for (int k = 0; k < _v4Stations.Count; k++)
                    {
                        if (_v4Stations[k].Go != null && _v4Stations[k].Kind == "crate" &&
                            (_v4Stations[k].Go.transform.position - p).sqrMagnitude < 0.16f)
                        { dup = true; break; }
                    }
                    if (dup) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.Kind = "crate";
                    string on = GetOrderNodeName(sp.m_itemPrefab);
                    info.Spawns = !string.IsNullOrEmpty(on) ? on : CleanName(sp.m_itemPrefab.name);
                    info.Choppable = sp.m_itemPrefab.GetComponent<WorkableItem>() != null;
                    info.Throwable = sp.m_itemPrefab.GetComponent<ThrowableItem>() != null;
                    info.IsPrep = sp.m_itemPrefab.GetComponent<PreparationContainer>() != null;
                    info.IsCookablePrep = sp.m_itemPrefab.GetComponent<CookablePreparationContainer>() != null;
                    info.CookerType = "";
                    info.IsFlammable = true;
                    _v4Stations.Add(info);
                }
            }
            catch { }

            try
            {
                RubbishBin[] bins = UnityEngine.Object.FindObjectsOfType<RubbishBin>();
                for (int i = 0; i < bins.Length; i++)
                {
                    if (bins[i] == null) continue;
                    GameObject go = bins[i].gameObject;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go; info.Id = gid; info.Kind = "bin"; info.Spawns = ""; info.CookerType = "";
                    _v4Stations.Add(info);
                }
            }
            catch { }

            try
            {
                Teleportal[] tps = UnityEngine.Object.FindObjectsOfType<Teleportal>();
                for (int i = 0; i < tps.Length; i++)
                {
                    Teleportal tp = tps[i];
                    if (tp == null) continue;
                    GameObject go = tp.gameObject;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.Portal = tp;
                    info.Kind = "switch_portal";
                    info.Spawns = "";
                    info.CookerType = "";
                    info.AcceptsPlayer = tp.GetComponent<TeleportalPlayerSender>() != null;
                    info.AcceptsItem = tp.GetComponent<TeleportalAttachmentSender>() != null;
                    _v4Stations.Add(info);
                }
            }
            catch { }

            try
            {
                ClientInteractable[] cis = UnityEngine.Object.FindObjectsOfType<ClientInteractable>();
                for (int i = 0; i < cis.Length; i++)
                {
                    ClientInteractable ci = cis[i];
                    if (ci == null) continue;
                    GameObject go = ci.gameObject;
                    if (go.GetComponent<Workstation>() != null || go.GetComponent<ClientWashingStation>() != null) continue;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    bool isSw = IsStandaloneSwitchObject(go);
                    bool isSpecial = isSw ||
                                     go.GetComponent<ClientSessionInteractable>() != null ||
                                     go.GetComponent<PilotMovement>() != null ||
                                     go.GetComponent<PilotRotation>() != null;
                    if (!isSpecial) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.Kind = "switch_portal";
                    info.Spawns = "";
                    info.CookerType = "";
                    info.AcceptsPlayer = true;
                    info.TerminalComp = go.GetComponent<Terminal>();
                    info.IsSwitch = isSw;
                    info.IsCannon = go.GetComponent<CannonSessionInteractable>() != null;
                    _v4Stations.Add(info);
                }
            }
            catch { }

            try
            {
                Interactable[] allIa = UnityEngine.Object.FindObjectsOfType<Interactable>();
                for (int i = 0; i < allIa.Length; i++)
                {
                    Interactable ia = allIa[i];
                    if (ia == null) continue;
                    GameObject go = ia.gameObject;
                    if (!IsStandaloneSwitchObject(go)) continue;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.Kind = "switch_portal";
                    info.Spawns = "";
                    info.CookerType = "";
                    info.AcceptsPlayer = true;
                    info.TerminalComp = go.GetComponent<Terminal>();
                    info.IsSwitch = true;
                    info.IsCannon = go.GetComponent<CannonSessionInteractable>() != null;
                    _v4Stations.Add(info);
                }
            }
            catch { }

            // Scan PilotMovement / PilotRotation moving floor platforms once per scene (BEFORE station IsDyn tagging!).
            // Note: Overcooked! 2's MovingPlatformSystem prefabs mount MovingFloor & platform counters as SIBLINGS of
            // MovingSection under a dedicated single-PilotMovement parent container (`par`), NOT as children of MovingSection.
            if (_v4Platforms.Count == 0)
            {
                try
                {
                    int plLm, plOm;
                    GetPhysicsMasks(out plLm, out plOm);
                    PilotMovement[] pms = UnityEngine.Object.FindObjectsOfType<PilotMovement>();
                    for (int i = 0; i < pms.Length; i++)
                    {
                        PilotMovement pm = pms[i];
                        if (pm == null || pm.gameObject == null) continue;
                        CachedPlatformInfo pi = new CachedPlatformInfo();
                        pi.Go = pm.gameObject;
                        pi.Id = pm.gameObject.GetInstanceID();
                        pi.Name = CleanName(pm.gameObject.name);
                        pi.IsRotation = (pm is PilotRotation);
                        pi.InitPos = pm.transform.position;
                        pi.InitRotY = pm.transform.eulerAngles.y;

                        Transform container = pm.transform;
                        Transform par = pm.transform.parent;
                        if (par != null && par.GetComponent<GridManager>() == null)
                        {
                            PilotMovement[] sibPms = par.GetComponentsInChildren<PilotMovement>(false);
                            if (sibPms != null && sibPms.Length == 1)
                                container = par;
                        }
                        _v4PlatformRootToId[container.gameObject.GetInstanceID()] = pi.Id;
                        _v4PlatformRootToId[pm.gameObject.GetInstanceID()] = pi.Id;

                        Collider[] childCols = container.GetComponentsInChildren<Collider>(false);
                        System.Collections.Generic.List<Collider> fCols = new System.Collections.Generic.List<Collider>(4);
                        if (childCols != null)
                        {
                            for (int ci = 0; ci < childCols.Length; ci++)
                            {
                                Collider cc = childCols[ci];
                                if (cc == null || cc.isTrigger || !cc.enabled || cc.gameObject == null) continue;
                                if (cc.GetComponentInParent<PlayerControls>() != null || cc.GetComponentInParent<PhysicalAttachment>() != null) continue;
                                _v4PlatformColToId[cc.GetInstanceID()] = pi.Id;
                                if (((1 << cc.gameObject.layer) & plLm) == 0) continue;
                                if (cc.GetComponent<AttachStation>() != null || cc.GetComponentInParent<AttachStation>() != null) continue;
                                Bounds cb = cc.bounds;
                                if (cb.size.x < 0.45f || cb.size.z < 0.45f) continue;
                                fCols.Add(cc);
                            }
                        }
                        pi.FloorCols = fCols.ToArray();
                        _v4Platforms.Add(pi);
                    }
                }
                catch { }
            }

            // Lowest station height = lowest kitchen floor reference (multi-floor levels like s_wizard_school_3_4 span ~2m).
            // Also tag stations mounted on secondary/moving GridManagers or Animators/PilotMovement (`IsDyn`) and cache InitPos.
            bool multiGrid = (GridManager.GetActiveCount() > 1);
            float minY = float.PositiveInfinity;
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null) continue;
                Vector3 sp = st.Go.transform.position;
                if (sp.y < minY) minY = sp.y;
                if (!_v4StationInitPos.ContainsKey(st.Id)) _v4StationInitPos[st.Id] = sp;
                bool isDyn = false;
                try
                {
                    if (multiGrid)
                    {
                        GridManager gm = st.Go.GetComponentInParent<GridManager>();
                        if (gm != null && !string.Equals(gm.gameObject.name, "GridManager", StringComparison.Ordinal))
                            isDyn = true;
                    }
                    if (!isDyn && st.Go.GetComponentInParent<PilotMovement>() != null) isDyn = true;
                    if (!isDyn && _v4PlatformRootToId.Count > 0)
                    {
                        Transform tr = st.Go.transform;
                        while (tr != null)
                        {
                            if (_v4PlatformRootToId.ContainsKey(tr.gameObject.GetInstanceID())) { isDyn = true; break; }
                            tr = tr.parent;
                        }
                    }
                }
                catch { }
                st.IsDyn = isDyn;
                _v4Stations[i] = st;
            }
            if (!float.IsInfinity(minY))
            {
                _sceneMinFloorY = float.IsNaN(_sceneMinFloorY) || newScene ? minY : Mathf.Min(_sceneMinFloorY, minY);
            }

            // Scan ground-layer slab colliders ONCE per scene to detect station-less vertical elevators (e.g. s_city_h3)
            // (previously re-ran FindObjectsOfType<Collider>() every 5s on all 42 non-lift levels -> 66ms CPU spikes!)
            if (newScene || _v4LiftCandCols.Count == 0)
            {
                try
                {
                    Travelator[] trvs = UnityEngine.Object.FindObjectsOfType<Travelator>();
                    _sceneHasTravelators = (trvs != null && trvs.Length > 0);
                }
                catch { _sceneHasTravelators = true; }
                try
                {
                    int glm, gom;
                    GetPhysicsMasks(out glm, out gom);
                    Collider[] allCols = UnityEngine.Object.FindObjectsOfType<Collider>();
                    for (int i = 0; i < allCols.Length; i++)
                    {
                        Collider col = allCols[i];
                        if (col == null || col.isTrigger || !col.enabled || col.gameObject == null || !col.gameObject.activeInHierarchy) continue;
                        if (((1 << col.gameObject.layer) & glm) == 0) continue;
                        if (col.GetComponentInParent<PilotMovement>() != null || _v4PlatformColToId.ContainsKey(col.GetInstanceID())) continue;
                        if (col.GetComponent<AttachStation>() != null) continue;
                        Bounds b = col.bounds;
                        if (b.size.x < 0.4f || b.size.x > 18.0f || b.size.z < 0.4f || b.size.z > 18.0f) continue;
                        int cid = col.GetInstanceID();
                        if (_v4LiftMinY.ContainsKey(cid)) continue;
                        _v4LiftCandCols.Add(col);
                        GridManager liftGm = col.GetComponentInParent<GridManager>();
                        bool isStFloor = (col.GetComponentInChildren<ClientAttachStation>() != null) ||
                            (liftGm != null && !string.Equals(liftGm.gameObject.name, "GridManager", StringComparison.Ordinal) &&
                             liftGm.GetComponentInChildren<ClientAttachStation>() != null);
                        LiftCandMeta lmeta = new LiftCandMeta();
                        lmeta.Col = col;
                        lmeta.Id = cid;
                        lmeta.IsStationKitchenFloor = isStFloor;
                        lmeta.CompactLift = (b.size.x <= 9.5f && b.size.z <= 9.5f);
                        lmeta.SinkingPad = (b.size.x <= 24.0f && b.size.z <= 24.0f);
                        _v4LiftCandMeta.Add(lmeta);
                        _v4LiftMinY[cid] = b.max.y;
                        _v4LiftMaxY[cid] = b.max.y;
                        _v4LiftRestMaxY[cid] = b.max.y;
                        _v4LiftStillTimer[cid] = 0f;
                        _v4LiftInitXZ[cid] = new Vector2(b.center.x, b.center.z);
                    }
                }
                catch { }
            }
            // Re-attach any already-confirmed vertical elevators into `_v4Stations` across 2s cache rebuilds
            foreach (var kv in _v4LiftColById)
            {
                Collider lcol = kv.Value;
                if (lcol == null || lcol.gameObject == null || !lcol.gameObject.activeInHierarchy) continue;
                if (!addedIds.Add(kv.Key)) continue;
                CachedStationInfo li = new CachedStationInfo();
                li.Go = lcol.gameObject;
                li.Id = kv.Key;
                li.Kind = "switch_portal";
                li.Spawns = "";
                li.CookerType = "";
                li.AcceptsPlayer = true;
                li.AcceptsItem = false;
                li.IsDyn = true;
                li.IsLift = true;
                li.LiftCol = lcol;
                _v4Stations.Add(li);
            }
        }


        private static bool IsStandaloneSwitchObject(GameObject go)
        {
            if (go == null) return false;
            if (go.GetComponent<SwitchStation>() != null ||
                go.GetComponent<SwitchCosmeticDecisions>() != null ||
                go.GetComponent<ToggleSwitchCosmeticDecisions>() != null)
                return true;
            if (go.GetComponent<Workstation>() != null ||
                go.GetComponent<ClientWashingStation>() != null ||
                go.GetComponent<WashingStation>() != null ||
                go.GetComponent<CookingStation>() != null ||
                go.GetComponent<MixingStation>() != null ||
                go.GetComponent<Plate>() != null ||
                go.GetComponent<PhysicalAttachment>() != null ||
                go.GetComponent<PlayerControls>() != null)
                return false;
            Interactable ia = go.GetComponent<Interactable>();
            if (ia != null &&
                (!string.IsNullOrEmpty(ia.m_onInteractStartedTrigger) ||
                 !string.IsNullOrEmpty(ia.m_onInteractEndedTrigger) ||
                 !string.IsNullOrEmpty(ia.m_onInteractImpulseTrigger)))
            {
                return true;
            }
            return false;
        }

        // ---------------------------------------------------------------
        private static ServerKitchenFlowControllerBase FindFlow()
        {
            IFlowController f = null;
            try { f = GameUtils.GetFlowController(); } catch { }
            ServerKitchenFlowControllerBase s = f as ServerKitchenFlowControllerBase;
            if (s == null)
            {
                // fallback: single-player always has an in-process server controller
                s = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            }
            return s;
        }

    }
}
