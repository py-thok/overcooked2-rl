using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Legacy full/step/stations/levelinfo exporters and static physics walkability census (isolated from the v4 hot path).
    /// </summary>
    public static partial class StateExtractor
    {
        public static string Collect(bool forceScan)
        {
            return Collect(forceScan, true);
        }

        public static string CollectStep()
        {
            float t0 = Time.realtimeSinceStartup;
            string curScene = SceneManager.GetActiveScene().name;
            bool sceneChanged = (curScene != _cachedScene) || (_players == null || _players.Length == 0);
            if (sceneChanged) _cachedScene = curScene;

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
            WritePlayers(w, sceneChanged);
            WriteCookers(w, sceneChanged);
            WriteMixers(w, sceneChanged);
            WriteSinks(w, sceneChanged);
            WriteItems(w, true);
            WriteOrders(w, flow);
            WriteFires(w);

            w.EndObject();
            string res = _stateSb.ToString();
            LastCollectMs = (Time.realtimeSinceStartup - t0) * 1000f;
            return res;
        }


        public static string Collect(bool forceScan, bool includeStatic)
        {
            float t0 = Time.realtimeSinceStartup;
            string curScene = SceneManager.GetActiveScene().name;
            if (forceScan) _cachedScene = curScene;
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
            WritePlayers(w, forceScan);
            WriteCookers(w, forceScan);
            WriteMixers(w, forceScan);
            WriteSinks(w, forceScan);
            WriteItems(w, forceScan);
            WriteOrders(w, flow);
            WriteFires(w);

            w.EndObject();

            if (includeStatic && (forceScan || Time.realtimeSinceStartup >= _nextStationScan))
            {
                _nextStationScan = Time.realtimeSinceStartup + 2f;
                try { _stationsJson = CollectStations(); } catch { }
            }
            if (includeStatic && (forceScan || Time.realtimeSinceStartup >= _nextLevelInfoScan))
            {
                _nextLevelInfoScan = Time.realtimeSinceStartup + 2f;
                try { _levelInfoJson = CollectLevelInfo(flow); } catch { }
            }
            string res = _stateSb.ToString();
            LastCollectMs = (Time.realtimeSinceStartup - t0) * 1000f;
            return res;
        }


        private static void WritePrefabMeta(JsonWriter w, GameObject prefab)
        {
            if (prefab == null) return;
            WorkableItem wi = prefab.GetComponent<WorkableItem>();
            GameObject finalPrefab = prefab;
            int guard = 0;
            while (finalPrefab != null && guard < 4)
            {
                WorkableItem cwi = finalPrefab.GetComponent<WorkableItem>();
                if (cwi == null || cwi.GetNextPrefab() == null) break;
                finalPrefab = cwi.GetNextPrefab();
                guard++;
            }
            string ordNode = GetOrderNodeName(prefab);
            if (ordNode == null && finalPrefab != null) ordNode = GetOrderNodeName(finalPrefab);
            if (ordNode != null) { w.Key("spawns_order_node"); w.Value(ordNode); }
            w.Key("spawns_choppable"); w.Value(wi != null);
            if (wi != null)
            {
                w.Key("spawns_chop_stages"); w.Value(wi.m_stages);
                GameObject nxt = wi.GetNextPrefab();
                w.Key("spawns_chopped_throwable"); w.Value(nxt != null && nxt.GetComponent<ThrowableItem>() != null);
            }
            w.Key("spawns_throwable"); w.Value(prefab.GetComponent<ThrowableItem>() != null);
            GameObject checkPrep = finalPrefab != null ? finalPrefab : prefab;
            bool isPrep = prefab.GetComponent<PreparationContainer>() != null || checkPrep.GetComponent<PreparationContainer>() != null;
            bool isCookPrep = prefab.GetComponent<CookablePreparationContainer>() != null || checkPrep.GetComponent<CookablePreparationContainer>() != null;
            if (isPrep) { w.Key("spawns_is_prep"); w.Value(true); }
            if (isCookPrep) { w.Key("spawns_is_cookable_prep"); w.Value(true); }
            CookingHandler ch = prefab.GetComponent<CookingHandler>();
            if (ch == null && checkPrep != null) ch = checkPrep.GetComponent<CookingHandler>();
            if (ch != null)
            {
                w.Key("spawns_cook_station"); w.Value(ch.m_stationType.ToString());
                if (ch.m_cookingType != null) { w.Key("spawns_cook_step"); w.Value(ch.m_cookingType.name); }
                w.Key("spawns_cook_time"); w.Value(ch.m_cookingtime);
            }
        }

        /// <summary>One-shot census of attach stations (STATIONS command).</summary>
        public static string CollectStations()
        {
            StringBuilder sb = new StringBuilder(8192);
            JsonWriter w = new JsonWriter(sb);
            w.BeginObject();
            w.Key("scene"); w.Value(SceneManager.GetActiveScene().name);
            GridManager grid = GridManager.GetActiveCount() > 0 ? GridManager.GetActive(0) : null;
            if (grid != null)
            {
                try
                {
                    Vector3 g0 = grid.GetPosFromGridLocation(new GridIndex(0, 0, 0));
                    Vector3 g1 = grid.GetPosFromGridLocation(new GridIndex(1, 0, 1));
                    w.Key("grid_origin"); WriteVec3(w, g0);
                    w.Key("cell_size"); WriteVec3(w, g1 - g0);
                }
                catch { }
            }
            // Track drying stations linked from WashingStations so we tag is_drying accurately!
            System.Collections.Generic.HashSet<int> dryingIds = new System.Collections.Generic.HashSet<int>();
            try
            {
                WashingStation[] allWs = UnityEngine.Object.FindObjectsOfType<WashingStation>();
                foreach (WashingStation ws in allWs)
                {
                    if (ws != null && ws.m_dryingStation != null)
                        dryingIds.Add(ws.m_dryingStation.gameObject.GetInstanceID());
                }
            }
            catch { }

            w.Key("stations");
            w.BeginArray();
            ClientAttachStation[] stations = UnityEngine.Object.FindObjectsOfType<ClientAttachStation>();
            foreach (ClientAttachStation st in stations)
            {
                if (st == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(st.gameObject.GetInstanceID());
                w.Key("name"); w.Value(CleanName(st.gameObject.name));
                Vector3 pos = st.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                if (grid != null)
                {
                    GridIndex gi = grid.GetGridLocationFromPos(pos);
                    w.Key("grid"); w.BeginArray(); w.Value(gi.X); w.Value(gi.Y); w.Value(gi.Z); w.EndArray();
                }
                else { w.Key("grid"); w.Null(); }
                // Export crate ingredient prefab & exact ground-truth prefab properties (zero hardcoding!)
                PickupItemSpawner spawner = st.gameObject.GetComponent<PickupItemSpawner>();
                if (spawner == null) spawner = st.gameObject.GetComponentInChildren<PickupItemSpawner>();
                if (spawner == null) spawner = st.gameObject.GetComponentInParent<PickupItemSpawner>();
                if (spawner != null && spawner.m_itemPrefab != null)
                {
                    w.Key("spawns"); w.Value(CleanName(spawner.m_itemPrefab.name));
                    WritePrefabMeta(w, spawner.m_itemPrefab);
                }
                else
                {
                    w.Key("spawns"); w.Null();
                }
                w.Key("is_serving"); w.Value(st.gameObject.GetComponent<ClientPlateStation>() != null);
                bool isDry = dryingIds.Contains(st.gameObject.GetInstanceID());
                w.Key("is_drying"); w.Value(isDry);
                w.Key("is_plate_return"); w.Value(!isDry && (st.gameObject.GetComponent<ClientPlateReturnStation>() != null || st.gameObject.CompareTag("PlateReturn")));
                w.Key("is_washing"); w.Value(st.gameObject.GetComponent<ClientWashingStation>() != null);
                w.Key("is_chopping_board"); w.Value(st.gameObject.GetComponent<Workstation>() != null);
                CookingStation cs = st.gameObject.GetComponent<CookingStation>();
                MixingStation ms = st.gameObject.GetComponent<MixingStation>();
                w.Key("is_mixer"); w.Value(ms != null);
                w.Key("is_cooker"); w.Value(cs != null || ms != null);
                if (cs != null) { w.Key("cooker_type"); w.Value(cs.m_stationType.ToString()); }
                else if (ms != null) { w.Key("cooker_type"); w.Value("Mixer"); }
                w.Key("is_bin"); w.Value(st.gameObject.GetComponent<RubbishBin>() != null);
                ServerConveyorStation scs = st.gameObject.GetComponent<ServerConveyorStation>();
                ConveyorStation conv = st.gameObject.GetComponent<ConveyorStation>();
                w.Key("is_conveyor"); w.Value(conv != null);
                if (scs != null && conv != null)
                {
                    try
                    {
                        w.Key("conveyor_speed"); w.Value(scs.GetConveySpeed());
                        GridManager cgm = GameUtils.GetGridManager(st.transform);
                        if (cgm != null)
                        {
                            GridIndex nxtGi = scs.GetNextGridIndex();
                            if (nxtGi.X != int.MaxValue)
                            {
                                Vector3 nxtPos = cgm.GetPosFromGridLocation(nxtGi);
                                w.Key("conveyor_next_pos"); WriteVec3(w, nxtPos);
                            }
                        }
                    }
                    catch { }
                }
                w.Key("is_flammable"); w.Value(st.gameObject.GetComponent<Flammable>() != null);
                bool isSwitch = false;
                try
                {
                    MonoBehaviour[] mbs = st.gameObject.GetComponents<MonoBehaviour>();
                    for (int mi = 0; mi < mbs.Length; mi++)
                    {
                        if (mbs[mi] == null) continue;
                        string tn = mbs[mi].GetType().Name;
                        if (tn.IndexOf("Switch", StringComparison.OrdinalIgnoreCase) >= 0 ||
                            tn.IndexOf("Button", StringComparison.OrdinalIgnoreCase) >= 0 ||
                            tn.IndexOf("Pilot", StringComparison.OrdinalIgnoreCase) >= 0 ||
                            tn.IndexOf("Lever", StringComparison.OrdinalIgnoreCase) >= 0)
                        {
                            isSwitch = true;
                            break;
                        }
                    }
                }
                catch { }
                w.Key("is_switch"); w.Value(isSwitch);
                w.EndObject();
            }
            // Also scan PickupItemSpawners that may NOT sit on a ClientAttachStation
            w.EndArray();
            w.Key("crates");
            w.BeginArray();
            PickupItemSpawner[] allSpawners = UnityEngine.Object.FindObjectsOfType<PickupItemSpawner>();
            foreach (PickupItemSpawner sp in allSpawners)
            {
                if (sp == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(sp.gameObject.GetInstanceID());
                w.Key("name"); w.Value(CleanName(sp.gameObject.name));
                w.Key("spawns"); w.Value(sp.m_itemPrefab != null ? CleanName(sp.m_itemPrefab.name) : null);
                WritePrefabMeta(w, sp.m_itemPrefab);
                Vector3 pos = sp.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                if (grid != null)
                {
                    GridIndex gi = grid.GetGridLocationFromPos(pos);
                    w.Key("grid"); w.BeginArray(); w.Value(gi.X); w.Value(gi.Y); w.Value(gi.Z); w.EndArray();
                }
                else { w.Key("grid"); w.Null(); }
                w.EndObject();
            }
            w.EndArray();
            // Export conveyor/auto-spawners (TriggerAttachedSpawn) for conveyor-fed levels (4-1, 5-1, Kevin 8)
            w.Key("auto_spawners");
            w.BeginArray();
            try
            {
                TriggerAttachedSpawn[] autoSp = UnityEngine.Object.FindObjectsOfType<TriggerAttachedSpawn>();
                foreach (TriggerAttachedSpawn tas in autoSp)
                {
                    if (tas == null || tas.m_attachmentPrefabs == null) continue;
                    w.BeginObject();
                    w.Key("name"); w.Value(CleanName(tas.gameObject.name));
                    Vector3 spos = tas.m_gridPointSelector != null ? tas.m_gridPointSelector.position : tas.transform.position;
                    w.Key("pos"); WriteVec3(w, spos);
                    w.Key("spawn_in_order"); w.Value(tas.m_spawnInOrder);
                    w.Key("prefabs");
                    w.BeginArray();
                    foreach (TriggerAttachedSpawn.WeightedPrefab wp in tas.m_attachmentPrefabs)
                    {
                        if (wp == null || wp.AttachmentPrefab == null) continue;
                        w.BeginObject();
                        w.Key("spawns"); w.Value(CleanName(wp.AttachmentPrefab.name));
                        w.Key("weight"); w.Value(wp.Weight);
                        WritePrefabMeta(w, wp.AttachmentPrefab);
                        w.EndObject();
                    }
                    w.EndArray();
                    w.EndObject();
                }
            }
            catch { }
            w.EndArray();

            // Export ALL occupied cells from ALL GridManagers at ANY (gx, gy, gz) by reading m_gridOccupancy directly!
            w.Key("grid_occupied");
            w.BeginArray();
            System.Collections.Generic.List<GridManager> allGms = new System.Collections.Generic.List<GridManager>();
            try
            {
                int gmCount = GridManager.GetActiveCount();
                for (int i = 0; i < gmCount; i++)
                {
                    GridManager gm = GridManager.GetActive(i);
                    if (gm != null && !allGms.Contains(gm)) allGms.Add(gm);
                }
            }
            catch { }
            try
            {
                GridManager[] foundGms = UnityEngine.Object.FindObjectsOfType<GridManager>();
                for (int i = 0; i < foundGms.Length; i++)
                {
                    if (foundGms[i] != null && !allGms.Contains(foundGms[i])) allGms.Add(foundGms[i]);
                }
            }
            catch { }
            for (int gmIdx = 0; gmIdx < allGms.Count; gmIdx++)
            {
                GridManager gm = allGms[gmIdx];
                System.Collections.Generic.Dictionary<GridIndex, GameObject> dict =
                    GetField(gm, "m_gridOccupancy") as System.Collections.Generic.Dictionary<GridIndex, GameObject>;
                if (dict != null)
                {
                    foreach (System.Collections.Generic.KeyValuePair<GridIndex, GameObject> kv in dict)
                    {
                        GameObject occ = kv.Value;
                        if (occ == null) continue;
                        GridIndex gi = kv.Key;
                        w.BeginObject();
                        Vector3 opos = occ.transform.position;
                        w.Key("pos"); WriteVec3(w, opos);
                        w.Key("grid"); w.BeginArray(); w.Value(gi.X); w.Value(gi.Y); w.Value(gi.Z); w.EndArray();
                        w.Key("gm_index"); w.Value(gmIdx);
                        w.Key("name"); w.Value(CleanName(occ.name));
                        w.Key("is_bin"); w.Value(occ.GetComponent<RubbishBin>() != null);
                        w.Key("is_flammable"); w.Value(occ.GetComponent<Flammable>() != null);
                        Travelator trav = occ.GetComponent<Travelator>();
                        w.Key("is_travelator"); w.Value(trav != null);
                        if (trav != null)
                        {
                            Vector3 tv = Vector3.zero;
                            try { tv = trav.CalculateVelocityAtPoint(opos, null); } catch { }
                            w.Key("travelator_vel"); WriteVec3(w, tv);
                        }
                        w.EndObject();
                    }
                }
            }
            w.EndArray();
            // Export exact Teleportal pairs (m_teleportPoint -> m_exitPortal)
            w.Key("portals");
            w.BeginArray();
            System.Collections.Generic.List<Vector3> portalSeedPositions = new System.Collections.Generic.List<Vector3>();
            try
            {
                Teleportal[] tps = UnityEngine.Object.FindObjectsOfType<Teleportal>();
                for (int i = 0; i < tps.Length; i++)
                {
                    Teleportal tp = tps[i];
                    if (tp == null) continue;
                    w.BeginObject();
                    w.Key("id"); w.Value(tp.gameObject.GetInstanceID());
                    w.Key("name"); w.Value(CleanName(tp.gameObject.name));
                    Vector3 ppos = tp.m_teleportPoint != null ? tp.m_teleportPoint.position : tp.transform.position;
                    w.Key("pos"); WriteVec3(w, ppos);
                    portalSeedPositions.Add(ppos);
                    if (tp.m_exitPortal != null)
                    {
                        Teleportal exitTp = tp.m_exitPortal.GetComponent<Teleportal>();
                        Vector3 epos = (exitTp != null && exitTp.m_teleportPoint != null) ? exitTp.m_teleportPoint.position : tp.m_exitPortal.transform.position;
                        w.Key("exit_id"); w.Value(tp.m_exitPortal.GetInstanceID());
                        w.Key("exit_pos"); WriteVec3(w, epos);
                        portalSeedPositions.Add(epos);
                    }
                    else
                    {
                        w.Key("exit_pos"); w.Null();
                    }
                    w.Key("accepts_player"); w.Value(tp.GetComponent<TeleportalPlayerSender>() != null);
                    w.Key("accepts_item"); w.Value(tp.GetComponent<TeleportalAttachmentSender>() != null);
                    w.Key("cooldown"); w.Value(tp.m_cooldownTime);
                    w.EndObject();
                }
            }
            catch { }
            w.EndArray();

            // Export dynamic mechanisms (moving platforms, rotating platforms, cannons, multi-GridManagers)
            w.Key("grid_managers");
            w.BeginArray();
            for (int gmIdx = 0; gmIdx < allGms.Count; gmIdx++)
            {
                GridManager gm = allGms[gmIdx];
                if (gm == null) continue;
                try
                {
                    Vector3 gm0 = gm.GetPosFromGridLocation(new GridIndex(0, 0, 0));
                    Vector3 gm1 = gm.GetPosFromGridLocation(new GridIndex(1, 0, 1));
                    w.BeginObject();
                    w.Key("index"); w.Value(gmIdx);
                    w.Key("name"); w.Value(CleanName(gm.gameObject.name));
                    w.Key("origin"); WriteVec3(w, gm0);
                    w.Key("cell_size"); WriteVec3(w, gm1 - gm0);
                    w.EndObject();
                }
                catch { }
            }
            w.EndArray();

            w.Key("dynamic_gimmicks");
            w.BeginArray();
            try
            {
                PilotMovement[] pms = UnityEngine.Object.FindObjectsOfType<PilotMovement>();
                foreach (PilotMovement pm in pms)
                {
                    if (pm == null) continue;
                    w.BeginObject();
                    w.Key("kind"); w.Value("pilot_movement");
                    w.Key("name"); w.Value(CleanName(pm.gameObject.name));
                    w.Key("pos"); WriteVec3(w, pm.transform.position);
                    w.Key("speed"); w.Value(pm.MoveSpeed);
                    w.EndObject();
                }
                PilotRotation[] prs = UnityEngine.Object.FindObjectsOfType<PilotRotation>();
                foreach (PilotRotation pr in prs)
                {
                    if (pr == null) continue;
                    w.BeginObject();
                    w.Key("kind"); w.Value("pilot_rotation");
                    w.Key("name"); w.Value(CleanName(pr.gameObject.name));
                    w.Key("pos"); WriteVec3(w, pr.transform.position);
                    w.EndObject();
                }
                ServerCannon[] cans = UnityEngine.Object.FindObjectsOfType<ServerCannon>();
                foreach (ServerCannon sc in cans)
                {
                    if (sc == null) continue;
                    w.BeginObject();
                    w.Key("kind"); w.Value("cannon");
                    w.Key("name"); w.Value(CleanName(sc.gameObject.name));
                    w.Key("pos"); WriteVec3(w, sc.transform.position);
                    w.EndObject();
                }
            }
            catch { }
            w.EndArray();

            // Exact Unity Physics walkability + thin-wall blocked-edge scan (GroundCast + OverlapSphere + SphereCast)
            WritePhysicsWalkability(w, grid, stations, portalSeedPositions);

            w.EndObject();
            return sb.ToString();
        }

        private static bool IsIgnorableObstacle(Collider col, float floorY)
        {
            if (col == null) return true;
            if (col.isTrigger) return true;
            if (col.bounds.max.y <= floorY + 0.22f) return true;
            Transform tr = col.transform;
            if (tr.GetComponentInParent<PlayerControls>() != null) return true;
            if (tr.GetComponentInParent<PhysicalAttachment>() != null) return true;
            if (tr.GetComponentInParent<Travelator>() != null) return true;
            if (tr.GetComponentInParent<Teleportal>() != null) return true;
            if (tr.GetComponentInParent<RespawnCollider>() != null) return true;
            return false;
        }

        private static bool TryProbeWalkableCell(Vector3 cellXZ, float refY, int landscapeMask, int obstacleMask, out float floorY)
        {
            floorY = refY;
            Vector3 origin = new Vector3(cellXZ.x, refY + 1.35f, cellXZ.z);
            RaycastHit[] hits = Physics.SphereCastAll(origin, 0.16f, Vector3.down, 2.7f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool foundFloor = false;
            float bestDiff = 999f;
            Collider floorCol = null;
            for (int i = 0; i < hits.Length; i++)
            {
                RaycastHit h = hits[i];
                if (h.collider == null) continue;
                if (_v4SinkingColIds.Count > 0 && _v4SinkingColIds.Contains(h.collider.GetInstanceID())) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue; // GroundCast c_maxGroundAngle = 58 deg
                float dy = Mathf.Abs(h.point.y - refY);
                if (dy > 0.85f) continue;
                Transform tr = h.collider.transform;
                if (tr.GetComponentInParent<RespawnCollider>() != null) continue;
                if (tr.GetComponentInParent<ClientAttachStation>() != null) continue;
                if (tr.GetComponentInParent<RubbishBin>() != null) continue;
                if (tr.GetComponentInParent<PickupItemSpawner>() != null) continue;
                if (tr.GetComponentInParent<PlayerControls>() != null) continue;
                if (tr.GetComponentInParent<PhysicalAttachment>() != null) continue;
                if (dy < bestDiff)
                {
                    bestDiff = dy;
                    floorY = h.point.y;
                    floorCol = h.collider;
                    foundFloor = true;
                }
            }
            if (!foundFloor) return false;

            // Reject cells inside a RespawnCollider hazard volume (pit/water/lava)
            Collider[] trigCols = Physics.OverlapSphere(new Vector3(cellXZ.x, floorY + 0.30f, cellXZ.z), 0.20f, ~0, QueryTriggerInteraction.Collide);
            for (int i = 0; i < trigCols.Length; i++)
            {
                if (trigCols[i] != null && trigCols[i].transform.GetComponentInParent<RespawnCollider>() != null)
                    return false;
            }

            // Body clearance at chef torso height (radius 0.28m, y = floorY + 0.58m)
            Collider[] obs = Physics.OverlapSphere(new Vector3(cellXZ.x, floorY + 0.58f, cellXZ.z), 0.28f, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < obs.Length; i++)
            {
                if (obs[i] == floorCol) continue;
                if (IsIgnorableObstacle(obs[i], floorY)) continue;
                return false;
            }
            return true;
        }

        private static bool IsEdgePassable(Vector3 p1, float y1, Vector3 p2, float y2, int landscapeMask, int obstacleMask)
        {
            if (Mathf.Abs(y2 - y1) > 0.72f) return false; // PlayerControls.MovementData.StepHeightMax = 0.65f
            float midY;
            Vector3 mid = (p1 + p2) * 0.5f;
            if (!TryProbeWalkableCell(mid, (y1 + y2) * 0.5f, landscapeMask, obstacleMask, out midY))
                return false;
            float baseH = Mathf.Max(y1, y2);
            Vector3 a = new Vector3(p1.x, baseH + 0.58f, p1.z);
            Vector3 b = new Vector3(p2.x, baseH + 0.58f, p2.z);
            Vector3 delta = b - a;
            float dist = delta.magnitude;
            if (dist < 1e-4f) return true;
            RaycastHit[] hits = Physics.SphereCastAll(a, 0.20f, delta / dist, dist, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < hits.Length; i++)
            {
                if (hits[i].collider == null) continue;
                if (IsIgnorableObstacle(hits[i].collider, baseH)) continue;
                return false;
            }
            return true;
        }

        private static void WritePhysicsWalkability(
            JsonWriter w,
            GridManager grid,
            ClientAttachStation[] stations,
            System.Collections.Generic.List<Vector3> portalSeedPositions)
        {
            w.Key("walkable_cells");
            w.BeginArray();
            System.Collections.Generic.List<int[]> blockedEdges = new System.Collections.Generic.List<int[]>();
            try
            {
                if (grid != null)
                {
                    Vector3 g0 = grid.GetPosFromGridLocation(new GridIndex(0, 0, 0));
                    Vector3 g1 = grid.GetPosFromGridLocation(new GridIndex(1, 0, 1));
                    float csx = Mathf.Abs(g1.x - g0.x); if (csx < 0.1f) csx = 1.2f;
                    float csz = Mathf.Abs(g1.z - g0.z); if (csz < 0.1f) csz = 1.2f;

                    int landscapeMask = ~0;
                    int obstacleMask = ~0;
                    GameObject[] pls = new GameObject[0];
                    try { pls = GameObject.FindGameObjectsWithTag("Player"); } catch { }
                    if (pls != null && pls.Length > 0 && pls[0] != null)
                    {
                        GroundCast gc = pls[0].GetComponent<GroundCast>();
                        if (gc != null)
                        {
                            object lm = GetField(gc, "m_landscapeMask");
                            if (lm is LayerMask) landscapeMask = ((LayerMask)lm).value;
                        }
                        int playerLayer = pls[0].layer;
                        int mask = 0;
                        for (int l = 0; l < 32; l++)
                        {
                            if (l == playerLayer) continue;
                            if (!Physics.GetIgnoreLayerCollision(playerLayer, l))
                                mask |= (1 << l);
                        }
                        if (mask != 0) obstacleMask = mask;
                    }

                    // Determine bounding box around all stations, players, and portals
                    int stMinGx = int.MaxValue, stMaxGx = int.MinValue, stMinGz = int.MaxValue, stMaxGz = int.MinValue;
                    System.Collections.Generic.List<Vector3> primarySeeds = new System.Collections.Generic.List<Vector3>();
                    System.Collections.Generic.List<Vector3> secondarySeeds = new System.Collections.Generic.List<Vector3>();
                    if (pls != null)
                    {
                        for (int i = 0; i < pls.Length; i++)
                        {
                            if (pls[i] == null) continue;
                            Vector3 p = pls[i].transform.position;
                            primarySeeds.Add(p);
                            int gx = Mathf.RoundToInt((p.x - g0.x) / csx);
                            int gz = Mathf.RoundToInt((p.z - g0.z) / csz);
                            if (gx < stMinGx) stMinGx = gx; if (gx > stMaxGx) stMaxGx = gx;
                            if (gz < stMinGz) stMinGz = gz; if (gz > stMaxGz) stMaxGz = gz;
                        }
                    }
                    for (int i = 0; i < portalSeedPositions.Count; i++)
                    {
                        Vector3 p = portalSeedPositions[i];
                        primarySeeds.Add(p);
                        int gx = Mathf.RoundToInt((p.x - g0.x) / csx);
                        int gz = Mathf.RoundToInt((p.z - g0.z) / csz);
                        if (gx < stMinGx) stMinGx = gx; if (gx > stMaxGx) stMaxGx = gx;
                        if (gz < stMinGz) stMinGz = gz; if (gz > stMaxGz) stMaxGz = gz;
                    }
                    try
                    {
                        PilotMovement[] pms = UnityEngine.Object.FindObjectsOfType<PilotMovement>();
                        foreach (PilotMovement pm in pms)
                        {
                            if (pm != null) primarySeeds.Add(pm.transform.position);
                        }
                    }
                    catch { }
                    int[] dxs = new int[] { 1, -1, 0, 0 };
                    int[] dzs = new int[] { 0, 0, 1, -1 };
                    for (int i = 0; i < stations.Length; i++)
                    {
                        if (stations[i] == null) continue;
                        Vector3 sp = stations[i].transform.position;
                        int gx = Mathf.RoundToInt((sp.x - g0.x) / csx);
                        int gz = Mathf.RoundToInt((sp.z - g0.z) / csz);
                        if (gx < stMinGx) stMinGx = gx; if (gx > stMaxGx) stMaxGx = gx;
                        if (gz < stMinGz) stMinGz = gz; if (gz > stMaxGz) stMaxGz = gz;
                    }
                    // Secondary interior seeds: only cardinal neighbors of stations strictly INSIDE station bbox
                    for (int i = 0; i < stations.Length; i++)
                    {
                        if (stations[i] == null) continue;
                        Vector3 sp = stations[i].transform.position;
                        int gx = Mathf.RoundToInt((sp.x - g0.x) / csx);
                        int gz = Mathf.RoundToInt((sp.z - g0.z) / csz);
                        for (int d = 0; d < 4; d++)
                        {
                            int ngx = gx + dxs[d], ngz = gz + dzs[d];
                            if (ngx > stMinGx && ngx < stMaxGx && ngz > stMinGz && ngz < stMaxGz)
                                secondarySeeds.Add(new Vector3(g0.x + ngx * csx, sp.y, g0.z + ngz * csz));
                        }
                    }

                    if (stMinGx <= stMaxGx)
                    {
                        int minGx = stMinGx - 3, maxGx = stMaxGx + 3;
                        int minGz = stMinGz - 3, maxGz = stMaxGz + 3;
                        var visited = new System.Collections.Generic.Dictionary<long, float>();
                        var compOf = new System.Collections.Generic.Dictionary<long, int>();
                        var isPrimaryComp = new System.Collections.Generic.HashSet<int>();
                        var q = new System.Collections.Generic.Queue<long>();
                        var blockedSet = new System.Collections.Generic.HashSet<string>();
                        int nextComp = 0;

                        System.Action<System.Collections.Generic.List<Vector3>, bool> runSeeds = (seedList, primary) =>
                        {
                            int bMinGx = primary ? minGx : stMinGx;
                            int bMaxGx = primary ? maxGx : stMaxGx;
                            int bMinGz = primary ? minGz : stMinGz;
                            int bMaxGz = primary ? maxGz : stMaxGz;
                            for (int si = 0; si < seedList.Count; si++)
                            {
                                Vector3 sp = seedList[si];
                                int sgx = Mathf.RoundToInt((sp.x - g0.x) / csx);
                                int sgz = Mathf.RoundToInt((sp.z - g0.z) / csz);
                                if (sgx < bMinGx || sgx > bMaxGx || sgz < bMinGz || sgz > bMaxGz) continue;
                                long skey = (((long)(sgx + 10000)) << 20) | (long)(sgz + 10000);
                                if (visited.ContainsKey(skey)) continue;
                                Vector3 scenter = new Vector3(g0.x + sgx * csx, sp.y, g0.z + sgz * csz);
                                float fy;
                                if (!TryProbeWalkableCell(scenter, sp.y, landscapeMask, obstacleMask, out fy)) continue;
                                int cid = nextComp++;
                                if (primary) isPrimaryComp.Add(cid);
                                visited[skey] = fy;
                                compOf[skey] = cid;
                                q.Enqueue(skey);
                                int compAdded = 1;
                                while (q.Count > 0 && visited.Count < 1600 && (primary || compAdded < 250))
                                {
                                    long curKey = q.Dequeue();
                                    int cgx = (int)((curKey >> 20) - 10000);
                                    int cgz = (int)((curKey & 0xFFFFF) - 10000);
                                    float cy = visited[curKey];
                                    Vector3 cp = new Vector3(g0.x + cgx * csx, cy, g0.z + cgz * csz);
                                    for (int d = 0; d < 4; d++)
                                    {
                                        int ngx = cgx + dxs[d];
                                        int ngz = cgz + dzs[d];
                                        if (ngx < bMinGx || ngx > bMaxGx || ngz < bMinGz || ngz > bMaxGz) continue;
                                        long nkey = (((long)(ngx + 10000)) << 20) | (long)(ngz + 10000);
                                        Vector3 np = new Vector3(g0.x + ngx * csx, cy, g0.z + ngz * csz);
                                        float ny;
                                        if (visited.ContainsKey(nkey))
                                        {
                                            ny = visited[nkey];
                                            if (!IsEdgePassable(cp, cy, np, ny, landscapeMask, obstacleMask))
                                            {
                                                string ek = cgx < ngx || (cgx == ngx && cgz < ngz)
                                                    ? (cgx + "," + cgz + "|" + ngx + "," + ngz)
                                                    : (ngx + "," + ngz + "|" + cgx + "," + cgz);
                                                if (blockedSet.Add(ek))
                                                    blockedEdges.Add(new int[] { cgx, cgz, ngx, ngz });
                                            }
                                            continue;
                                        }
                                        if (!TryProbeWalkableCell(np, cy, landscapeMask, obstacleMask, out ny)) continue;
                                        if (!IsEdgePassable(cp, cy, np, ny, landscapeMask, obstacleMask))
                                        {
                                            string ek = cgx < ngx || (cgx == ngx && cgz < ngz)
                                                ? (cgx + "," + cgz + "|" + ngx + "," + ngz)
                                                : (ngx + "," + ngz + "|" + cgx + "," + cgz);
                                            if (blockedSet.Add(ek))
                                                blockedEdges.Add(new int[] { cgx, cgz, ngx, ngz });
                                            continue;
                                        }
                                        visited[nkey] = ny;
                                        compOf[nkey] = cid;
                                        compAdded++;
                                        q.Enqueue(nkey);
                                    }
                                }
                            }
                        };

                        runSeeds(primarySeeds, true);
                        runSeeds(secondarySeeds, false);

                        foreach (var kv in visited)
                        {
                            int gx = (int)((kv.Key >> 20) - 10000);
                            int gz = (int)((kv.Key & 0xFFFFF) - 10000);
                            int cid = compOf[kv.Key];
                            w.BeginArray();
                            w.Value(gx);
                            w.Value(gz);
                            w.Value(kv.Value);
                            w.Value(cid);
                            w.Value(isPrimaryComp.Contains(cid) ? 1 : 0);
                            w.EndArray();
                        }
                    }
                }
            }
            catch { }
            w.EndArray();

            w.Key("blocked_edges");
            w.BeginArray();
            for (int i = 0; i < blockedEdges.Count; i++)
            {
                int[] e = blockedEdges[i];
                w.BeginArray();
                w.Value(e[0]); w.Value(e[1]); w.Value(e[2]); w.Value(e[3]);
                w.EndArray();
            }
            w.EndArray();
        }

        /// <summary>Export complete level rules, recipes, physics & scoring config (LEVELINFO command).</summary>
        public static string CollectLevelInfo(ServerKitchenFlowControllerBase flow)
        {
            StringBuilder sb = new StringBuilder(8192);
            JsonWriter w = new JsonWriter(sb);
            w.BeginObject();
            w.Key("scene"); w.Value(SceneManager.GetActiveScene().name);
            KitchenLevelConfigBase cfg = null;
            try { cfg = GameUtils.GetLevelConfig() as KitchenLevelConfigBase; } catch { }
            if (cfg != null)
            {
                w.Key("time_limit"); w.Value(cfg.GetTimeLimit());
                w.Key("order_lifetime"); w.Value(cfg.m_orderLifetime);
                w.Key("time_between_orders"); w.Value(cfg.m_timeBetweenOrders);
                w.Key("plate_return_time"); w.Value(cfg.m_plateReturnTime);
                w.Key("recipes_before_timer_starts"); w.Value(cfg.m_recipesBeforeTimerStarts);
                if (cfg.m_hazardInfo != null && cfg.m_hazardInfo.FireConfigData != null)
                {
                    FireConfigData fc = cfg.m_hazardInfo.FireConfigData;
                    w.Key("fire_config");
                    w.BeginObject();
                    w.Key("flammability_time"); w.Value(fc.FlammabilityTime);
                    w.Key("fire_recovery_time"); w.Value(fc.FireRecoveryTime);
                    w.Key("cooldown_time"); w.Value(fc.CooldownTime);
                    w.Key("encouragement_supressed_time"); w.Value(fc.EncouragementSupressedTime);
                    w.Key("cooldown_supressed_time"); w.Value(fc.CooldownSupressedTime);
                    w.EndObject();
                }
                RoundData rd = null;
                try { rd = cfg.GetRoundData(); } catch { }
                w.Key("recipes");
                w.BeginArray();
                if (rd != null && rd.m_recipes != null && rd.m_recipes.m_recipes != null)
                {
                    foreach (RecipeList.Entry entry in rd.m_recipes.m_recipes)
                    {
                        if (entry == null || entry.m_order == null) continue;
                        w.BeginObject();
                        w.Key("name"); w.Value(entry.m_order.name);
                        w.Key("score"); w.Value(entry.m_scoreForMeal);
                        w.Key("weight"); w.Value(entry.m_weight);
                        w.Key("tree"); WriteOrderDefNode(w, entry.m_order);
                        w.EndObject();
                    }
                }
                w.EndArray();
            }
            GameConfig gc = null;
            try { gc = GameUtils.GetGameConfig(); } catch { }
            if (gc != null)
            {
                w.Key("timeout_penalty"); w.Value(gc.RecipeTimeOutPointLoss);
                w.Key("singleplayer_chop_multiplier"); w.Value(gc.SingleplayerChopTimeMultiplier);
                w.Key("tip_boundaries");
                w.BeginArray();
                if (gc.TipBoundaries != null)
                {
                    foreach (RecipeTipBoundary tb in gc.TipBoundaries)
                    {
                        w.BeginObject();
                        w.Key("pct"); w.Value(tb.PercentageTimeRemaining);
                        w.Key("score"); w.Value(tb.ScoreValue);
                        w.EndObject();
                    }
                }
                w.EndArray();
            }
            KitchenFlowControllerBase kfc = UnityEngine.Object.FindObjectOfType<KitchenFlowControllerBase>();
            if (kfc != null)
            {
                w.Key("max_orders"); w.Value(kfc.m_maxOrdersAllowed);
            }
            try
            {
                FireExtinguishSpray fes = UnityEngine.Object.FindObjectOfType<FireExtinguishSpray>();
                if (fes != null)
                {
                    w.Key("extinguisher_config");
                    w.BeginObject();
                    w.Key("extinguish_time"); w.Value(fes.m_exinguishTime);
                    w.Key("spray_angle"); w.Value(fes.m_sprayAngleInDegrees);
                    w.Key("spray_distance"); w.Value(fes.m_sprayDistance);
                    w.EndObject();
                }
                WashingStation wsCfg = UnityEngine.Object.FindObjectOfType<WashingStation>();
                if (wsCfg != null)
                {
                    w.Key("wash_time"); w.Value(wsCfg.m_cleanPlateTime);
                }
            }
            catch { }
            // Player physics params from first PlayerControls
            if (_players != null && _players.Length > 0 && _players[0] != null)
            {
                PlayerControls pc = _players[0].GetComponent<PlayerControls>();
                if (pc != null && pc.Movement != null)
                {
                    w.Key("movement");
                    w.BeginObject();
                    w.Key("run_speed"); w.Value(pc.Movement.RunSpeed);
                    w.Key("turn_speed"); w.Value(pc.Movement.TurnSpeed);
                    w.Key("dash_speed"); w.Value(pc.Movement.DashSpeed);
                    w.Key("dash_time"); w.Value(pc.Movement.DashTime);
                    w.Key("dash_cooldown"); w.Value(pc.Movement.DashCooldown);
                    w.Key("max_speed"); w.Value(pc.Movement.MaxSpeed);
                    w.Key("pickup_delay"); w.Value(pc.m_pickupDelay);
                    w.EndObject();
                }
                AttachmentThrower thr = _players[0].GetComponent<AttachmentThrower>();
                if (thr != null)
                {
                    w.Key("throw");
                    w.BeginObject();
                    w.Key("force"); w.Value(thr.m_throwForce);
                    w.Key("inclination"); w.Value(thr.m_throwInclination);
                    w.EndObject();
                }
                try
                {
                    AnimationEventData aed = _players[0].GetComponentInChildren<AnimationEventData>();
                    if (aed != null)
                    {
                        float clipDur = 0f, trigTime = 0f;
                        aed.GetTriggerData("Chop", "Impact", out clipDur, out trigTime);
                        w.Key("chop_clip_duration"); w.Value(clipDur);
                        w.Key("chop_trigger_time"); w.Value(trigTime);
                    }
                }
                catch { }
            }
            // Export available campaign scenes from SceneDirectoryData for multi-level export
            try
            {
                GameSession sess = GameUtils.GetGameSession();
                SceneDirectoryData dir = sess != null && sess.Progress != null ? sess.Progress.GetSceneDirectory() : null;
                if (dir != null && dir.Scenes != null)
                {
                    w.Key("campaign_scenes");
                    w.BeginArray();
                    for (int i = 0; i < dir.Scenes.Length; i++)
                    {
                        if (dir.Scenes[i] == null || dir.Scenes[i].SceneVarients == null) continue;
                        for (int v = 0; v < dir.Scenes[i].SceneVarients.Length; v++)
                        {
                            if (dir.Scenes[i].SceneVarients[v] != null && !string.IsNullOrEmpty(dir.Scenes[i].SceneVarients[v].SceneName))
                            {
                                w.Value(dir.Scenes[i].SceneVarients[v].SceneName);
                                break;
                            }
                        }
                    }
                    w.EndArray();
                }
            }
            catch { }
            w.EndObject();
            return sb.ToString();
        }

        private static void WriteOrderDefNode(JsonWriter w, OrderDefinitionNode node)
        {
            if (node == null) { w.Null(); return; }
            w.BeginObject();
            w.Key("type"); w.Value(node.GetType().Name);
            w.Key("name"); w.Value(node.name);
            CookedCompositeOrderNode ccon = node as CookedCompositeOrderNode;
            if (ccon != null)
            {
                w.Key("cooking_step"); w.Value(ccon.m_cookingStep != null ? ccon.m_cookingStep.name : null);
                w.Key("progress"); w.Value(ccon.m_progress.ToString());
            }
            MixedCompositeOrderNode mcon = node as MixedCompositeOrderNode;
            if (mcon != null)
            {
                w.Key("cooking_step"); w.Value("Mixer");
                w.Key("progress"); w.Value(mcon.m_progress.ToString());
            }
            CompositeOrderNode comp = node as CompositeOrderNode;
            if (comp != null && comp.m_composition != null)
            {
                w.Key("children");
                w.BeginArray();
                foreach (OrderDefinitionNode child in comp.m_composition)
                    WriteOrderDefNode(w, child);
                w.EndArray();
            }
            w.EndObject();
        }

        private static void WriteCookers(JsonWriter w, bool forceScan)
        {
            // The static registry ServerCookingHandler.GetCookingHandlers()
            // proved unreliable in s_sushi_1_4 (empty despite live pots), so
            // scan the scene directly and cache.
            if (forceScan || Time.realtimeSinceStartup >= _nextCookerScan)
            {
                _nextCookerScan = Time.realtimeSinceStartup + 2f;
                try { _cookers = UnityEngine.Object.FindObjectsOfType<ServerCookingHandler>(); }
                catch { _cookers = new ServerCookingHandler[0]; }
            }
            w.Key("cookers");
            w.BeginArray();
            foreach (ServerCookingHandler h in _cookers)
            {
                if (h == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(h.gameObject.GetInstanceID());
                w.Key("name"); w.Value(CleanName(h.gameObject.name));
                Vector3 pos = h.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("grid"); WriteGridIndex(w, pos);
                w.Key("station_type"); w.Value(h.GetRequiredStationType().ToString());
                try { w.Key("cook_step"); w.Value(h.AccessCookingType != null ? h.AccessCookingType.name : null); } catch { }
                float progress = 0f, cookTime = 0f;
                try { progress = h.GetCookingProgress(); } catch { }
                try { cookTime = h.AccessCookingTime; } catch { }
                w.Key("progress"); w.Value(progress);
                w.Key("cook_time"); w.Value(cookTime);
                w.Key("is_cooked"); w.Value(h.IsCooked());
                w.Key("is_burning"); w.Value(h.IsBurning());
                ServerFlammable flm = h.GetComponent<ServerFlammable>();
                w.Key("on_fire"); w.Value(flm != null && flm.OnFire());
                try { w.Key("state"); w.Value(h.GetCookedOrderState().ToString()); }
                catch { w.Key("state"); w.Null(); }
                w.Key("contents"); WriteContents(w, h.gameObject);
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteMixers(JsonWriter w, bool forceScan)
        {
            if (forceScan || Time.realtimeSinceStartup >= _nextMixerScan)
            {
                _nextMixerScan = Time.realtimeSinceStartup + 2f;
                try { _mixers = UnityEngine.Object.FindObjectsOfType<ServerMixingHandler>(); }
                catch { _mixers = new ServerMixingHandler[0]; }
            }
            w.Key("mixers");
            w.BeginArray();
            foreach (ServerMixingHandler m in _mixers)
            {
                if (m == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(m.gameObject.GetInstanceID());
                w.Key("name"); w.Value(CleanName(m.gameObject.name));
                Vector3 pos = m.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("grid"); WriteGridIndex(w, pos);
                float prog = 0f, mtime = 10f;
                try { prog = m.GetMixingProgress(); } catch { }
                try { mtime = m.AccessMixingTime; } catch { }
                w.Key("progress"); w.Value(prog);
                w.Key("mix_time"); w.Value(mtime);
                w.Key("is_mixed"); w.Value(m.IsMixed());
                w.Key("is_overmixed"); w.Value(m.IsOverMixed());
                try { w.Key("state"); w.Value(m.GetMixedOrderState().ToString()); }
                catch { w.Key("state"); w.Null(); }
                w.Key("contents"); WriteContents(w, m.gameObject);
                w.EndObject();
            }
            w.EndArray();
        }

    }
}
