using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// v4 Snapshot Hot-Path Entry Points (CollectStepV4, CollectStatus, CollectLevelInfoSafe) and JSON serializers for players, items (shared utensil cook/mix writer), live stations, platforms, ego terrain grids, sinks, fires, and orders. Must run on Unity main thread.
    /// </summary>
    public static partial class StateExtractor
    {
        private static readonly StringBuilder _stateSb = new StringBuilder(32768);
        private static readonly StringBuilder _statusSb = new StringBuilder(512);
        public static float LastPlayersMs;
        public static float LastItemsMs;
        public static float LastStationsMs;
        public static float LastEgoMs;


        /// <summary>
        /// Ultra-lightweight status check: ZERO PhysX raycasts, ZERO FindObjectsOfType!
        /// Safe to poll during scene unload/reload without risking SIGSEGV.
        /// </summary>
        public static string CollectStatus()
        {
            _statusSb.Length = 0;
            JsonWriter w = new JsonWriter(_statusSb);
            w.BeginObject();
            string curScene = SceneManager.GetActiveScene().name;
            w.Key("scene"); w.Value(curScene);
            bool isTransitionScene = string.IsNullOrEmpty(curScene)
                || curScene == "Loading" || curScene == "Boot" || curScene == "Ident" || curScene == "StartScreen";
            ServerKitchenFlowControllerBase flow = null;
            bool roundActive = false;
            bool flowExists = false;
            bool flowInRound = false;
            bool mainPaused = false;
            int nPlayers = 0;
            if (!isTransitionScene)
            {
                // Avoid UnityEngine.Object.FindObjectOfType / FindGameObjectsWithTag during Loading/Boot/StartScreen:
                // calling scene-wide native object scans mid-unload triggers Unity 2017 Linux SIGSEGV (rc=-11).
                try
                {
                    IFlowController fc = GameUtils.GetFlowController();
                    flow = fc as ServerKitchenFlowControllerBase;
                }
                catch { flow = null; }
                flowExists = (flow != null);
                flowInRound = (flow != null && flow.InRound);
                try { mainPaused = TimeManager.IsPaused(TimeManager.PauseLayer.Main); } catch { }
                roundActive = flowInRound && !mainPaused;
                if (flowExists)
                {
                    try
                    {
                        GameObject[] pls = GameObject.FindGameObjectsWithTag("Player");
                        nPlayers = pls != null ? pls.Length : 0;
                    }
                    catch { }
                }
            }
            w.Key("in_round"); w.Value(roundActive);
            w.Key("round_active"); w.Value(roundActive);
            w.Key("flow_exists"); w.Value(flowExists);
            w.Key("flow_in_round"); w.Value(flowInRound);
            w.Key("main_paused"); w.Value(mainPaused);
            w.Key("user_count"); w.Value(EnvControl.GetUserCount());
            w.Key("players"); w.Value(nPlayers);
            float elapsed = -1f;
            int totalScore = 0;
            if (flow != null)
            {
                try
                {
                    object timer = flow.RoundTimer;
                    if (timer != null)
                    {
                        object e = GetProp(timer, "TimeElapsed");
                        if (e is float) elapsed = (float)e;
                    }
                    ServerTeamMonitor mon = flow.GetMonitorForTeam(TeamID.One);
                    if (mon != null && mon.Score != null) totalScore = mon.Score.GetTotalScore();
                }
                catch { }
            }
            w.Key("time_elapsed"); w.Value(elapsed);
            w.Key("score"); w.Value(totalScore);
            w.EndObject();
            return _statusSb.ToString();
        }

        /// <summary>Safe levelinfo-only scan (ZERO PhysX walkability scan).</summary>
        public static string CollectLevelInfoSafe()
        {
            ServerKitchenFlowControllerBase flow = FindFlow();
            try
            {
                _levelInfoJson = CollectLevelInfo(flow);
            }
            catch { }
            return _levelInfoJson;
        }

        /// <summary>Latest station census JSON (refreshed in Collect).</summary>
        public static string StationsJson { get { return _stationsJson; } }

        /// <summary>Latest level config / recipe graph JSON.</summary>
        public static string LevelInfoJson { get { return _levelInfoJson; } }


        /// <summary>
        /// v4 Full Dynamic Snapshot:
        ///   - True round_active & 2P user_count
        ///   - Live dynamic stations (real-time transform.position + activeInHierarchy + has_item)
        ///   - Full continuous chop progress (including m_subProgress) + is_workable
        ///   - Per-chef is_interacting / is_piloting + 9x9 Ego Live Physical Terrain Grid (zero static GridManager!)
        ///   - Optional skill_meta from SkillExecutor
        /// </summary>
        public static string CollectStepV4(string skillMetaJson)
        {
            float t0 = Time.realtimeSinceStartup;
            string curScene = SceneManager.GetActiveScene().name;
            bool sceneChanged = (curScene != _cachedScene) || (_players == null || _players.Length < 2);
            if (sceneChanged)
            {
                _cachedScene = curScene;
                _itemCompCache.Clear();
            }

            _seq++;
            _stateSb.Length = 0;
            JsonWriter w = new JsonWriter(_stateSb);
            w.BeginObject();
            w.Key("seq"); w.Value(_seq);
            w.Key("t"); w.Value(Time.time);
            w.Key("scene"); w.Value(curScene);

            ServerKitchenFlowControllerBase flow;
            bool roundActive = EnvControl.IsRoundActive(out flow);
            w.Key("in_round"); w.Value(roundActive);
            w.Key("round_active"); w.Value(roundActive);
            w.Key("user_count"); w.Value(EnvControl.GetUserCount());

            WriteRound(w, flow);
            // Scan players BEFORE EnsureV4StationsCache (so EnsurePhysicsMasks has _players[0]) and BEFORE
            // WritePlayers (so _sceneMinFloorY, _hazardCols, and _v4SinkingColIds are valid on step 0!).
            GetPlayersCached(sceneChanged);
            EnsureV4StationsCache(curScene, sceneChanged);
            RefreshStationMotion(sceneChanged);
            RefreshItemHostMap();
            RefreshChefStatesAndFires();
            if (roundActive)
            {
                float tR0 = Time.realtimeSinceStartup;
                ComputeReachability();
                UpdateEverReachCore();
                LastReachMs = (Time.realtimeSinceStartup - tR0) * 1000f;
            }
            float tP0 = Time.realtimeSinceStartup;
            WritePlayers(w, false);
            LastPlayersMs = (Time.realtimeSinceStartup - tP0) * 1000f;
            // v4.6 teammate throw legality: chef `ci` holding a throwable item can THROW_AT teammate `1-ci`
            // when teammate is throw-reachable (1.2-7.6m), not incapacitated, and either empty-handed (catch)
            // or on a separate island (_reachAlias[1] != 0, lands at teammate's feet across the gap).
            int mateThr0 = 0, mateThr1 = 0;
            if (roundActive && _players != null && _players.Length >= 2)
            {
                bool separateIslands = (_reachAlias[1] != 0);
                for (int ci = 0; ci < 2; ci++)
                {
                    int mate = 1 - ci;
                    GameObject mgo = _players[mate];
                    if (mgo != null && _chefHeldObjs[ci] != null && _chefCanThrow[ci]
                        && !IsChefIncapacitated(mgo)
                        && (_chefHeldObjs[mate] == null || separateIslands)
                        && (IsThrowReachableFor(ci, mgo.transform.position)
                            || (separateIslands && IsCrossIslandThrowReachableFor(ci, mgo.transform.position, 18.0f))))
                    {
                        if (ci == 0) mateThr0 = 1;
                        else mateThr1 = 1;
                    }
                }
            }
            w.Key("mate_thr"); w.BeginArray(); w.Value(mateThr0); w.Value(mateThr1); w.EndArray();
            w.Key("ever_reach_core"); w.BeginArray(); w.Value(_everReachCoreUnion.Count); w.Value(_everReachBothCount); w.EndArray();
            w.Key("reach_dbg"); w.BeginArray(); w.Value(LastReachCells0); w.Value(LastReachCells1); w.Value(_reachAlias[1]); w.Value(Mathf.Round(LastReachMs * 100f) / 100f); w.EndArray();
            WriteCookers(w, sceneChanged);
            WriteMixers(w, sceneChanged);
            WriteSinks(w, sceneChanged);
            float tI0 = Time.realtimeSinceStartup;
            WriteItems(w, sceneChanged);
            LastItemsMs = (Time.realtimeSinceStartup - tI0) * 1000f;
            WriteOrders(w, flow);
            WriteFires(w, sceneChanged);
            float tS0 = Time.realtimeSinceStartup;
            WriteLiveStationsV4(w, false, false);
            LastStationsMs = (Time.realtimeSinceStartup - tS0) * 1000f;
            WritePlatformsV4(w);
            _reachValid = false;
            float tE0 = Time.realtimeSinceStartup;
            if (roundActive)
            {
                WriteEgoGridsV4(w);
            }
            else
            {
                w.Key("ego_grids"); w.BeginArray(); w.EndArray();
            }
            LastEgoMs = (Time.realtimeSinceStartup - tE0) * 1000f;
            if (!string.IsNullOrEmpty(skillMetaJson))
            {
                _stateSb.Append(",\"skill_meta\":").Append(skillMetaJson);
            }

            w.EndObject();
            string res = _stateSb.ToString();
            LastCollectMs = (Time.realtimeSinceStartup - t0) * 1000f;
            return res;
        }

        private static readonly int[] _egoDyBuf = new int[81];
        private static readonly float[] _egoTvXBuf = new float[81];
        private static readonly float[] _egoTvZBuf = new float[81];

        private static void WriteEgoGridsV4(JsonWriter w)
        {
            EnsurePhysicsMasks(SceneManager.GetActiveScene().name);
            w.Key("ego_grids");
            w.BeginArray();
            if (_players != null)
            {
                int nP = Mathf.Min(2, _players.Length);
                for (int pi = 0; pi < nP; pi++)
                {
                    GameObject pgo = _players[pi];
                    if (pgo == null)
                    {
                        w.Null();
                        continue;
                    }
                    Vector3 center = pgo.transform.position;
                    w.BeginObject();
                    w.Key("flags");
                    w.BeginArray();
                    for (int r = 0; r < 9; r++)
                    {
                        float dz = (4 - r) * 1.2f; // row 0 = North (+Z), row 8 = South (-Z)
                        for (int c = 0; c < 9; c++)
                        {
                            float dx = (c - 4) * 1.2f; // col 0 = West (-X), col 8 = East (+X)
                            float fy;
                            Vector2 tv;
                            byte fl = ProbeCellFast(
                                new Vector3(center.x + dx, center.y, center.z + dz),
                                center.y,
                                _cachedLandscapeMask,
                                _cachedObstacleMask,
                                out fy,
                                out tv);
                            int cellIdx = r * 9 + c;
                            _egoDyBuf[cellIdx] = Mathf.RoundToInt(Mathf.Clamp(fy - center.y, -2.0f, 2.0f) * 10f);
                            _egoTvXBuf[cellIdx] = tv.x;
                            _egoTvZBuf[cellIdx] = tv.y;
                            w.Value((int)fl);
                        }
                    }
                    w.EndArray();
                    w.Key("dy");
                    w.BeginArray();
                    for (int idx = 0; idx < 81; idx++) w.Value(_egoDyBuf[idx]);
                    w.EndArray();
                    w.Key("trav");
                    w.BeginArray();
                    for (int idx = 0; idx < 81; idx++)
                    {
                        if (_egoTvXBuf[idx] != 0f || _egoTvZBuf[idx] != 0f)
                        {
                            w.BeginArray();
                            w.Value(idx);
                            w.Value(Mathf.Round(_egoTvXBuf[idx] * 100f) / 100f);
                            w.Value(Mathf.Round(_egoTvZBuf[idx] * 100f) / 100f);
                            w.EndArray();
                        }
                    }
                    w.EndArray();
                    w.EndObject();
                }
            }
            w.EndArray();
        }

        private static void WritePlatformsV4(JsonWriter w)
        {
            w.Key("platforms");
            w.BeginArray();
            int gid0 = 0, gid1 = 0;
            Vector2 fvelTmp;
            if (_players != null && _players.Length > 0 && _players[0] != null)
                GetChefFloorMotion(_players[0], out gid0, out fvelTmp);
            if (_players != null && _players.Length > 1 && _players[1] != null)
                GetChefFloorMotion(_players[1], out gid1, out fvelTmp);

            for (int i = 0; i < _v4Platforms.Count; i++)
            {
                CachedPlatformInfo pi = _v4Platforms[i];
                if (pi.Go == null || !pi.Go.activeInHierarchy) continue;
                _objById[pi.Id] = pi.Go;

                int onMask = 0;
                if (gid0 == pi.Id) onMask |= 1;
                if (gid1 == pi.Id) onMask |= 2;

                Vector3 defaultBoardPos;
                Vector3 centerRef = pi.Go.transform.position;
                bool hasBoard = TryComputePlatformBoardPoint(pi, centerRef, out defaultBoardPos);

                int pInt = 0;
                if (hasBoard && _reachValid && _players != null)
                {
                    for (int ci = 0; ci < 2 && ci < _players.Length; ci++)
                    {
                        if (_players[ci] == null) continue;
                        if ((onMask & (1 << ci)) != 0) continue; // already standing on this platform
                        Vector3 bpChef;
                        if (TryComputePlatformBoardPoint(pi, _players[ci].transform.position, out bpChef))
                        {
                            if (IsReachableFor(ci, bpChef, true, -0.55f, 0.82f))
                                pInt |= (1 << ci);
                        }
                    }
                }

                w.BeginObject();
                w.Key("id"); w.Value(pi.Id);
                w.Key("name"); w.Value(pi.Name);
                w.Key("is_rot"); w.Value(pi.IsRotation);
                w.Key("pos"); WriteVec3(w, pi.Go.transform.position);
                w.Key("board_pos"); WriteVec3(w, defaultBoardPos);
                w.Key("p_int"); w.Value(pInt);
                w.Key("on_mask"); w.Value(onMask);
                w.Key("rot_y"); w.Value(Mathf.Round(pi.Go.transform.eulerAngles.y * 100f) / 100f);
                w.Key("init_pos"); WriteVec3(w, pi.InitPos);
                w.Key("init_rot_y"); w.Value(Mathf.Round(pi.InitRotY * 100f) / 100f);
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteLiveStationsV4(JsonWriter w, bool forceScan, bool allowRebuild = true)
        {
            string curScene = SceneManager.GetActiveScene().name;
            if (forceScan || (allowRebuild && (curScene != _v4StationScene || Time.realtimeSinceStartup >= _nextV4StationScan)))
            {
                RebuildV4StationsCache(curScene);
            }

            _objById.Clear();
            if (_players != null)
            {
                for (int i = 0; i < _players.Length; i++)
                {
                    if (_players[i] != null)
                        _objById[_players[i].GetInstanceID()] = _players[i];
                }
            }
            if (_items != null)
            {
                for (int i = 0; i < _items.Length; i++)
                {
                    if (_items[i] != null && _items[i].gameObject != null)
                        _objById[_items[i].gameObject.GetInstanceID()] = _items[i].gameObject;
                }
            }
            for (int i = 0; i < _liveFires.Count; i++)
            {
                if (_liveFires[i] != null && _liveFires[i].gameObject != null)
                    _objById[_liveFires[i].gameObject.GetInstanceID()] = _liveFires[i].gameObject;
            }

            w.Key("stations");
            w.BeginArray();
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null || !st.Go.activeInHierarchy) continue;
                _objById[st.Id] = st.Go;

                Vector3 pos = (st.IsLift && st.LiftCol != null)
                    ? new Vector3(st.LiftCol.bounds.center.x, st.LiftCol.bounds.max.y, st.LiftCol.bounds.center.z)
                    : (st.Portal != null && st.Portal.m_teleportPoint != null
                        ? st.Portal.m_teleportPoint.position
                        : st.Go.transform.position);

                bool hasItem = StationHasItem(st);
                bool stOnFire = _onFireIds.Contains(st.Id);
                int pInt, pWrk, pThr;
                ComputeStationMasks(st, hasItem, stOnFire, out pInt, out pWrk, out pThr);
                w.BeginObject();
                w.Key("id"); w.Value(st.Id);
                w.Key("kind"); w.Value(st.Kind);
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("has_item"); w.Value(hasItem);
                if (stOnFire) { w.Key("on_fire"); w.Value(true); }
                w.Key("p_int"); w.Value(pInt);
                w.Key("p_wrk"); w.Value(pWrk);
                w.Key("p_thr"); w.Value(pThr);
                bool dynNow = _v4StationDynNow.Contains(st.Id) || st.IsDyn;
                if (!dynNow)
                {
                    Vector3 ipos;
                    if (_v4StationInitPos.TryGetValue(st.Id, out ipos) && (pos - ipos).sqrMagnitude > 0.04f)
                        dynNow = true;
                }
                if (dynNow)
                {
                    w.Key("is_dyn"); w.Value(true);
                    Vector2 sv;
                    if (_v4StationVel.TryGetValue(st.Id, out sv) && (sv.x * sv.x + sv.y * sv.y > 1e-4f))
                    {
                        w.Key("vel");
                        w.BeginArray();
                        w.Value(Mathf.Round(sv.x * 100f) / 100f);
                        w.Value(Mathf.Round(sv.y * 100f) / 100f);
                        w.EndArray();
                    }
                    float svy;
                    if (_v4StationVy.TryGetValue(st.Id, out svy) && Mathf.Abs(svy) > 0.02f)
                    {
                        w.Key("vy"); w.Value(Mathf.Round(svy * 100f) / 100f);
                    }
                }
                if (st.AttachStation != null) { w.Key("has_attach"); w.Value(true); }
                if (!string.IsNullOrEmpty(st.Spawns)) { w.Key("spawns"); w.Value(st.Spawns); }
                if (st.Choppable) { w.Key("choppable"); w.Value(true); }
                if (st.Throwable) { w.Key("throwable"); w.Value(true); }
                if (st.IsPrep) { w.Key("is_prep"); w.Value(true); }
                if (st.IsCookablePrep) { w.Key("is_cookable_prep"); w.Value(true); }
                if (!string.IsNullOrEmpty(st.CookerType)) { w.Key("cooker_type"); w.Value(st.CookerType); }
                if (st.IsDrying) { w.Key("is_drying"); w.Value(true); }
                if (st.IsFlammable) { w.Key("is_flammable"); w.Value(true); }
                if (st.Portal != null)
                {
                    w.Key("is_portal"); w.Value(true);
                    w.Key("accepts_player"); w.Value(st.AcceptsPlayer);
                    w.Key("accepts_item"); w.Value(st.AcceptsItem);
                    if (st.Portal.m_exitPortal != null)
                    {
                        Teleportal etp = st.Portal.m_exitPortal.GetComponent<Teleportal>();
                        Vector3 epos = (etp != null && etp.m_teleportPoint != null)
                            ? etp.m_teleportPoint.position
                            : st.Portal.m_exitPortal.transform.position;
                        w.Key("exit_pos"); WriteVec3(w, epos);
                    }
                }
                else if (st.IsLift && st.LiftCol != null)
                {
                    w.Key("is_portal"); w.Value(true);
                    w.Key("is_lift"); w.Value(true);
                    w.Key("accepts_player"); w.Value(true);
                    w.Key("accepts_item"); w.Value(false);
                    float lmin, lmax;
                    if (_v4LiftMinY.TryGetValue(st.Id, out lmin) && _v4LiftMaxY.TryGetValue(st.Id, out lmax))
                    {
                        float otherY = (Mathf.Abs(pos.y - lmin) < Mathf.Abs(pos.y - lmax)) ? lmax : lmin;
                        w.Key("exit_pos"); WriteVec3(w, new Vector3(pos.x, otherY, pos.z));
                    }
                }
                else if (st.TerminalComp != null)
                {
                    w.Key("is_terminal"); w.Value(true);
                    if (st.TerminalComp.m_pilotableObject != null)
                    {
                        w.Key("exit_pos"); WriteVec3(w, st.TerminalComp.m_pilotableObject.transform.position);
                        w.Key("pilot_target_id"); w.Value(st.TerminalComp.m_pilotableObject.gameObject.GetInstanceID());
                    }
                }
                else if (st.IsSwitch)
                {
                    w.Key("is_switch"); w.Value(true);
                }
                else if (st.IsCannon)
                {
                    w.Key("is_cannon"); w.Value(true);
                }
                else if (st.Conveyor != null)
                {
                    try
                    {
                        GridManager cgm = GameUtils.GetGridManager(st.Go.transform);
                        if (cgm != null)
                        {
                            GridIndex nxtGi = st.Conveyor.GetNextGridIndex();
                            if (nxtGi.X != int.MaxValue)
                            {
                                Vector3 nxtPos = cgm.GetPosFromGridLocation(nxtGi);
                                w.Key("conv_next"); WriteVec3(w, nxtPos);
                            }
                        }
                    }
                    catch { }
                }
                w.EndObject();
            }
            w.EndArray();
        }


        private static void WriteRound(JsonWriter w, ServerKitchenFlowControllerBase flow)
        {
            w.Key("round");
            w.BeginObject();
            float elapsed = -1f, limit = -1f;
            int baseScore = 0, tips = 0, deductions = 0, totalScore = 0, mult = 0, combo = 0, deliveries = 0;
            if (flow != null)
            {
                object timer = flow.RoundTimer;
                if (timer != null)
                {
                    object e = GetProp(timer, "TimeElapsed");
                    if (e is float) elapsed = (float)e;
                    object l = GetField(timer, "m_timeLimit");
                    if (l is float) limit = (float)l;
                }
                try
                {
                    ServerTeamMonitor mon = flow.GetMonitorForTeam(TeamID.One);
                    if (mon != null && mon.Score != null)
                    {
                        baseScore = mon.Score.TotalBaseScore;
                        tips = mon.Score.TotalTipsScore;
                        deductions = mon.Score.TotalTimeExpireDeductions;
                        totalScore = mon.Score.GetTotalScore();
                        mult = mon.Score.TotalMultiplier;
                        combo = mon.Score.TotalCombo;
                        deliveries = mon.Score.TotalSuccessfulDeliveries;
                    }
                }
                catch { }
            }
            w.Key("time_elapsed"); w.Value(elapsed);
            w.Key("time_limit"); w.Value(limit);
            w.Key("time_remaining"); w.Value(limit >= 0f ? Mathf.Max(limit - elapsed, 0f) : -1f);
            w.Key("score"); w.Value(totalScore);
            w.Key("base_score"); w.Value(baseScore);
            w.Key("tips"); w.Value(tips);
            w.Key("deductions"); w.Value(deductions);
            w.Key("multiplier"); w.Value(mult);
            w.Key("combo"); w.Value(combo);
            w.Key("deliveries"); w.Value(deliveries);
            w.EndObject();
        }

        private static void WritePlayers(JsonWriter w, bool forceScan)
        {
            _heldIds.Clear();
            if (forceScan || _players == null || _players.Length < 2 || Time.realtimeSinceStartup >= _nextPlayerScan)
            {
                _nextPlayerScan = Time.realtimeSinceStartup + 1.0f;
                try { _players = GameObject.FindGameObjectsWithTag("Player"); }
                catch { _players = new GameObject[0]; }
                Array.Sort(_players, delegate (GameObject a, GameObject b)
                {
                    return string.CompareOrdinal(a.name, b.name);
                });
            }
            if (forceScan || Time.realtimeSinceStartup >= _nextGridScan)
            {
                _nextGridScan = Time.realtimeSinceStartup + 5f;
                _grid = GridManager.GetActiveCount() > 0 ? GridManager.GetActive(0) : null;
            }

            w.Key("grid");
            w.BeginObject();
            w.Key("active"); w.Value(_grid != null);
            if (_grid != null)
            {
                try
                {
                    Point3 hs = _grid.AccessGridHalfSize;
                    w.Key("half_size"); w.BeginArray();
                    w.Value(hs.X); w.Value(hs.Y); w.Value(hs.Z);
                    w.EndArray();
                }
                catch { w.Key("half_size"); w.Null(); }
            }
            else { w.Key("half_size"); w.Null(); }
            w.EndObject();

            w.Key("players");
            w.BeginArray();
            for (int i = 0; i < _players.Length; i++)
            {
                GameObject go = _players[i];
                if (go == null) continue;
                w.BeginObject();
                w.Key("i"); w.Value(i);
                w.Key("id"); w.Value(go.GetInstanceID());
                w.Key("name"); w.Value(go.name);

                Vector3 pos = go.transform.position;
                Vector3 fwd = go.transform.forward;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("fwd"); WriteVec3(w, fwd);
                Rigidbody rb = go.GetComponent<Rigidbody>();
                w.Key("vel"); WriteVec3(w, rb != null ? rb.velocity : Vector3.zero);
                w.Key("grid"); WriteGridIndex(w, pos);

                PlayerControls pc = go.GetComponent<PlayerControls>();
                int playerId = -1;
                if (pc != null && pc.ControlScheme != null)
                    playerId = (int)pc.ControlScheme.Player;
                w.Key("player_id"); w.Value(playerId);

                // Movement input maps directly to world axes:
                //   world_dir = (signX * inputX, -signY * inputY)
                // (PlayerControlsHelper.GetControlAxis). Expose the per-level
                // inversion signs so clients can convert directions exactly.
                int signX = 1, signY = 1;
                if (pc != null)
                {
                    object mov = GetField(pc, "m_movement");
                    if (mov != null)
                    {
                        object ix = GetField(mov, "XAxisAllignment");
                        object iy = GetField(mov, "YAxisAllignment");
                        if (ix != null && (int)ix != 0) signX = -1;
                        if (iy != null && (int)iy != 0) signY = -1;
                    }
                }
                w.Key("move_sign"); w.BeginArray(); w.Value(signX); w.Value(signY); w.EndArray();

                // Echo current inputs (human in sniff mode, bot in drive mode)
                w.Key("input");
                if (pc != null && pc.ControlScheme != null)
                {
                    PlayerControls.ControlSchemeData cs = pc.ControlScheme;
                    w.BeginObject();
                    w.Key("move"); w.BeginArray();
                    w.Value(cs.m_moveX != null ? cs.m_moveX.GetValue() : 0f);
                    w.Value(cs.m_moveY != null ? cs.m_moveY.GetValue() : 0f);
                    w.EndArray();
                    w.Key("pickup"); w.Value(cs.m_pickupButton != null && cs.m_pickupButton.IsDown());
                    w.Key("use"); w.Value(cs.m_worksurfaceUseButton != null && cs.m_worksurfaceUseButton.IsDown());
                    w.Key("dash"); w.Value(cs.m_dashButton != null && cs.m_dashButton.IsDown());
                    w.EndObject();
                }
                else w.Null();

                w.Key("is_interacting");
                bool isInteracting = false;
                int interactingId = 0;
                bool isTeleporting = IsChefTeleporting(go);
                bool isIncap = IsChefIncapacitated(go);
                bool isPiloting = (pc != null && !pc.enabled && !isTeleporting && !isIncap);
                if (pc != null)
                {
                    try
                    {
                        ClientInteractable curCi = pc.GetCurrentlyInteracting();
                        if (curCi != null)
                        {
                            isInteracting = true;
                            interactingId = curCi.gameObject.GetInstanceID();
                        }
                    }
                    catch { }
                }
                w.Value(isInteracting);
                w.Key("interacting_id"); w.Value(interactingId);
                w.Key("is_piloting"); w.Value(isPiloting);
                w.Key("incap"); w.Value(isIncap);
                w.Key("raw_ok"); w.Value(isIncap ? 0 : ComputeRawMoveOk(go, isPiloting));

                w.Key("held");
                GameObject held = null;
                ServerPlayerAttachmentCarrier sac = go.GetComponent<ServerPlayerAttachmentCarrier>();
                if (sac != null)
                {
                    try { held = sac.InspectCarriedItem(); } catch { }
                }
                else
                {
                    IPlayerCarrier carrier = (IPlayerCarrier)go.GetComponent(typeof(IPlayerCarrier));
                    if (carrier != null)
                    {
                        try { held = carrier.InspectCarriedItem(PlayerAttachTarget.Default); } catch { }
                    }
                }
                if (held == null) w.Null();
                else
                {
                    _heldIds.Add(held.GetInstanceID());
                    WriteItem(w, held);
                }
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteSinks(JsonWriter w, bool forceScan)
        {
            if (forceScan || Time.realtimeSinceStartup >= _nextSinkScan)
            {
                _nextSinkScan = Time.realtimeSinceStartup + 2f;
                try { _sinks = UnityEngine.Object.FindObjectsOfType<ServerWashingStation>(); }
                catch { _sinks = new ServerWashingStation[0]; }
            }
            w.Key("sinks");
            w.BeginArray();
            foreach (ServerWashingStation s in _sinks)
            {
                if (s == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(s.gameObject.GetInstanceID());
                Vector3 pos = s.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("grid"); WriteGridIndex(w, pos);
                object pc = GetField(s, "m_plateCount");
                w.Key("plate_count"); w.Value(pc is int ? (int)pc : 0);
                float ct = ToFloat(GetField(s, "m_cleaningTimer"));
                w.Key("cleaning_timer"); w.Value(ct >= 0f ? ct : 0f);
                WashingStation ws = s.GetComponent<WashingStation>();
                w.Key("clean_plate_time"); w.Value(ws != null ? ws.m_cleanPlateTime : 2f);
                if (ws != null && ws.m_dryingStation != null)
                {
                    w.Key("drying_pos"); WriteVec3(w, ws.m_dryingStation.transform.position);
                }
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteFires(JsonWriter w, bool forceScan)
        {
            w.Key("fires");
            w.BeginArray();
            if (_liveFires.Count > 0)
            {
                for (int i = 0; i < _liveFires.Count; i++)
                {
                    ServerFlammable f = _liveFires[i];
                    if (f == null || f.gameObject == null) continue;
                    bool lit = false;
                    try { lit = f.OnFire(); } catch { }
                    if (!lit) continue;
                    w.BeginObject();
                    w.Key("id"); w.Value(f.gameObject.GetInstanceID());
                    Vector3 pos = f.transform.position;
                    w.Key("pos"); WriteVec3(w, pos);
                    w.Key("grid"); WriteGridIndex(w, pos);
                    float fstr = ToFloat(GetField(f, "m_fireStrength"));
                    w.Key("intensity"); w.Value(fstr >= 0f ? fstr : 1.0f);
                    Flammable flCfg = f.GetComponent<Flammable>();
                    if (flCfg != null) { w.Key("spread_radius"); w.Value(flCfg.m_fireSpreadRadius); }
                    w.EndObject();
                }
            }
            else
            {
                try
                {
                    foreach (ServerFlammable f in ServerFlammable.GetAllOnFire())
                    {
                        if (f == null || f.gameObject == null) continue;
                        bool lit = false;
                        try { lit = f.OnFire(); } catch { }
                        if (!lit) continue;
                        w.BeginObject();
                        w.Key("id"); w.Value(f.gameObject.GetInstanceID());
                        Vector3 pos = f.transform.position;
                        w.Key("pos"); WriteVec3(w, pos);
                        w.Key("grid"); WriteGridIndex(w, pos);
                        float fstr = ToFloat(GetField(f, "m_fireStrength"));
                        w.Key("intensity"); w.Value(fstr >= 0f ? fstr : 1.0f);
                        Flammable flCfg = f.GetComponent<Flammable>();
                        if (flCfg != null) { w.Key("spread_radius"); w.Value(flCfg.m_fireSpreadRadius); }
                        w.EndObject();
                    }
                }
                catch { }
            }
            w.EndArray();
        }

        private static void WriteOrders(JsonWriter w, ServerKitchenFlowControllerBase flow)
        {
            w.Key("orders");
            w.BeginArray();
            if (flow != null)
            {
                object ordersObj = null;
                try
                {
                    ServerTeamMonitor mon = flow.GetMonitorForTeam(TeamID.One);
                    if (mon != null && mon.OrdersController != null)
                        ordersObj = GetField(mon.OrdersController, "m_activeOrders");
                }
                catch { }
                IEnumerable orders = ordersObj as IEnumerable;
                if (orders != null)
                {
                    foreach (object o in orders)
                    {
                        // OrderController.ServerOrderData: public fields
                        // ID (OrderID.m_id), Remaining, Lifetime, RecipeListEntry (RecipeList.Entry)
                        w.BeginObject();
                        object id = GetField(o, "ID");
                        object idVal = id != null ? GetField(id, "m_id") : null;
                        w.Key("id"); if (idVal != null) w.Value(Convert.ToInt64(idVal)); else w.Null();
                        w.Key("remaining"); w.Value(ToFloat(GetField(o, "Remaining")));
                        w.Key("lifetime"); w.Value(ToFloat(GetField(o, "Lifetime")));
                        object entry = GetField(o, "RecipeListEntry");
                        object orderDef = entry != null ? GetField(entry, "m_order") : null;
                        UnityEngine.Object uo = orderDef as UnityEngine.Object;
                        w.Key("recipe"); w.Value(uo != null ? uo.name : null);
                        w.EndObject();
                    }
                }
            }
            w.EndArray();
        }

        // ---------------------------------------------------------------
        private static void WriteVec3(JsonWriter w, Vector3 v)
        {
            w.BeginArray();
            w.Value(v.x); w.Value(v.y); w.Value(v.z);
            w.EndArray();
        }

        private static void WriteGridIndex(JsonWriter w, Vector3 pos)
        {
            if (_grid == null) { w.Null(); return; }
            GridIndex gi;
            try { gi = _grid.GetGridLocationFromPos(pos); }
            catch { w.Null(); return; }
            w.BeginArray();
            w.Value(gi.X); w.Value(gi.Y); w.Value(gi.Z);
            w.EndArray();
        }

    }
}
