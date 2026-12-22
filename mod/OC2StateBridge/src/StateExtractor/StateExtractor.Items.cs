using System;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Unified world-item and held-item JSON serializers (WriteItems, WriteItem, WriteContents, WriteNode)
    /// sharing a single WriteUtensilCookMixFields() helper so held and world utensils can never drift out of sync.
    /// </summary>
    public static partial class StateExtractor
    {
        private static readonly System.Collections.Generic.Dictionary<int, string> _cookStationTypeNames =
            new System.Collections.Generic.Dictionary<int, string>(16);
        private static readonly System.Collections.Generic.Dictionary<int, string> _cookProgNames =
            new System.Collections.Generic.Dictionary<int, string>(8);
        private static readonly System.Collections.Generic.Dictionary<int, string> _mixProgNames =
            new System.Collections.Generic.Dictionary<int, string>(8);

        private static string GetCachedEnumName<TEnum>(System.Collections.Generic.Dictionary<int, string> cache, TEnum val)
        {
            int k = Convert.ToInt32(val);
            string s;
            if (!cache.TryGetValue(k, out s))
            {
                s = val.ToString();
                cache[k] = s;
            }
            return s;
        }

        private static void WriteUtensilCookMixFields(JsonWriter w, ServerCookingHandler sch, ServerMixingHandler smh)
        {
            if (sch != null)
            {
                float cp = 0f, ct = 0f;
                try { cp = sch.GetCookingProgress(); } catch { }
                try { ct = sch.AccessCookingTime; } catch { }
                w.Key("cook_progress"); w.Value(cp);
                w.Key("cook_time"); w.Value(ct);
                w.Key("cook_station_type"); w.Value(GetCachedEnumName(_cookStationTypeNames, sch.GetRequiredStationType()));
                try { w.Key("cook_step"); w.Value(sch.AccessCookingType != null ? sch.AccessCookingType.name : null); } catch { }
                w.Key("is_cooked"); w.Value(sch.IsCooked());
                w.Key("is_burning"); w.Value(sch.IsBurning());
            }
            if (smh != null)
            {
                float mp = 0f, mt = 0f;
                try { mp = smh.GetMixingProgress(); } catch { }
                try { mt = smh.AccessMixingTime; } catch { }
                w.Key("mix_progress"); w.Value(mp);
                w.Key("mix_time"); w.Value(mt);
                w.Key("is_mixed"); w.Value(smh.IsMixed());
                w.Key("is_overmixed"); w.Value(smh.IsOverMixed());
            }
        }

        private static void WriteItems(JsonWriter w, bool forceScan)
        {
            // Loose/carried items: scan PhysicalAttachment periodically AND immediately whenever any newly
            // spawned/chopped held or station-hosted item ID is not yet in `_knownItemIds` (zero 0.3s blind window!).
            bool needItemRescan = forceScan || _items == null || Time.realtimeSinceStartup >= _nextItemScan;
            if (!needItemRescan)
            {
                foreach (int hid in _heldIds)
                {
                    if (!_knownItemIds.Contains(hid)) { needItemRescan = true; break; }
                }
                if (!needItemRescan)
                {
                    foreach (int iid in _itemHostIdx.Keys)
                    {
                        if (!_knownItemIds.Contains(iid)) { needItemRescan = true; break; }
                    }
                }
            }
            if (needItemRescan)
            {
                _nextItemScan = Time.realtimeSinceStartup + 1.5f;
                try { _items = UnityEngine.Object.FindObjectsOfType<PhysicalAttachment>(); }
                catch { _items = new PhysicalAttachment[0]; }
                _knownItemIds.Clear();
                for (int ki = 0; ki < _items.Length; ki++)
                {
                    if (_items[ki] != null && _items[ki].gameObject != null)
                        _knownItemIds.Add(_items[ki].gameObject.GetInstanceID());
                }
            }
            w.Key("items");
            w.BeginArray();
            foreach (PhysicalAttachment pa in _items)
            {
                if (pa == null) continue;
                GameObject go = pa.gameObject;
                if (IsGhostOrStackedItem(go)) continue;
                int iidForHost = go.GetInstanceID();
                CachedItemComps ic = GetCachedItemComps(go);
                bool heldNow = _heldIds.Contains(iidForHost);
                w.BeginObject();
                w.Key("id"); w.Value(iidForHost);
                w.Key("name"); w.Value(ic.CleanName);
                w.Key("is_held"); w.Value(heldNow);
                Vector3 pos = go.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("grid"); WriteGridIndex(w, pos);
                w.Key("kind"); w.Value(ic.Kind);
                if (ic.OrderNodeName != null) { w.Key("order_node"); w.Value(ic.OrderNodeName); }
                if (ic.IsPrep) { w.Key("is_prep_container"); w.Value(true); }
                if (ic.IsCookPrep) { w.Key("is_cookable_prep"); w.Value(true); }
                bool isFlying = (ic.ThrowableItem != null && ic.ThrowableItem.IsFlying());
                w.Key("is_throwable"); w.Value(CanObjectBeThrown(go));
                if (isFlying) { w.Key("is_flying"); w.Value(true); }
                if (ic.HasContents)
                {
                    w.Key("contents"); WriteContents(w, go);
                }
                else if (ic.CleanStack != null)
                {
                    GameObject topPl = ic.ServerStack != null ? ic.ServerStack.InspectTopOfStack() : null;
                    if (topPl != null && GetContainerContentsCount(topPl) > 0)
                    {
                        w.Key("contents"); WriteContents(w, topPl);
                    }
                }
                ServerCookingHandler sch = ic.CookHandler;
                ServerMixingHandler smh = ic.MixHandler;
                WriteUtensilCookMixFields(w, sch, smh);
                // v4.3 exact physical host station, host_on_fire & on_cooker truth (zero distance guessing!)
                string hostKind = heldNow ? "held" : "floor";
                int hostId = 0;
                GameObject hostGo = null;
                bool onCooker = false;
                bool hostOnFire = false;
                bool hostIsDyn = false;
                Vector2 hostVel = Vector2.zero;
                if (!heldNow)
                {
                    int hIdx;
                    if (_itemHostIdx.TryGetValue(iidForHost, out hIdx) && hIdx >= 0 && hIdx < _v4Stations.Count)
                    {
                        CachedStationInfo hst = _v4Stations[hIdx];
                        hostId = hst.Id;
                        hostGo = hst.Go;
                        hostKind = hst.IsMixingStation ? "mixing_station" : hst.Kind;
                        hostOnFire = _onFireIds.Contains(hostId);
                        hostIsDyn = _v4StationDynNow.Contains(hostId) || hst.IsDyn;
                        if (hostIsDyn)
                        {
                            _v4StationVel.TryGetValue(hostId, out hostVel);
                        }
                        int itemCnt = GetContainerContentsCount(go);
                        if (sch != null && hst.CookerComp != null)
                        {
                            bool typeMatch = false;
                            try { typeMatch = (hst.CookerComp.m_stationType == sch.GetRequiredStationType()); }
                            catch { typeMatch = true; }
                            if (typeMatch)
                            {
                                if (itemCnt <= 0 || sch.IsCooked())
                                {
                                    onCooker = true;
                                }
                                else if (hst.ServerCooker != null)
                                {
                                    object oOn = GetField(hst.ServerCooker, "m_isTurnedOn");
                                    onCooker = (oOn is bool) ? (bool)oOn : true;
                                }
                                else
                                {
                                    onCooker = true;
                                }
                            }
                        }
                        if (smh != null && hst.IsMixingStation)
                        {
                            if (itemCnt <= 0)
                            {
                                onCooker = true;
                            }
                            else if (smh.IsOverMixed())
                            {
                                onCooker = false;
                            }
                            else if (hst.ServerMixer != null)
                            {
                                object oOn = GetField(hst.ServerMixer, "m_bMixerOn");
                                onCooker = ((oOn is bool) ? (bool)oOn : true) || smh.IsMixed();
                            }
                            else
                            {
                                onCooker = true;
                            }
                        }
                    }
                }
                w.Key("host_id"); w.Value(hostId);
                w.Key("host_kind"); w.Value(hostKind);
                w.Key("on_cooker"); w.Value(onCooker);
                if (hostOnFire) { w.Key("host_on_fire"); w.Value(true); }
                if (hostIsDyn)
                {
                    w.Key("host_is_dyn"); w.Value(true);
                    if (hostVel.x * hostVel.x + hostVel.y * hostVel.y > 1e-4f)
                    {
                        w.Key("host_vel");
                        w.BeginArray();
                        w.Value(Mathf.Round(hostVel.x * 100f) / 100f);
                        w.Value(Mathf.Round(hostVel.y * 100f) / 100f);
                        w.EndArray();
                    }
                }
                bool selfOnFire = false;
                ServerFlammable iflm = ic.Flammable;
                if (iflm != null)
                {
                    try { selfOnFire = iflm.OnFire(); } catch { }
                    w.Key("on_fire"); w.Value(selfOnFire);
                    if (selfOnFire)
                    {
                        float fs = ToFloat(GetField(iflm, "m_fireStrength"));
                        w.Key("fire_strength"); w.Value(fs >= 0f ? fs : 1.0f);
                    }
                }
                int ipInt, ipWrk, ipThr;
                ComputeItemMasks(go, ic, pos, heldNow, isFlying, hostKind, hostGo, hostIsDyn, selfOnFire || hostOnFire, out ipInt, out ipWrk, out ipThr);
                w.Key("p_int"); w.Value(ipInt);
                w.Key("p_wrk"); w.Value(ipWrk);
                w.Key("p_thr"); w.Value(ipThr);
                if (ic.PlateStackBase != null)
                {
                    try { w.Key("plate_count"); w.Value(ic.PlateStackBase.GetCount()); } catch { }
                    w.Key("is_dirty_stack"); w.Value(ic.DirtyStack != null);
                }
                if (ic.ClientWorkable != null || ic.ServerWorkable != null)
                {
                    w.Key("is_workable"); w.Value(true);
                    int stages = (ic.WorkableItem != null && ic.WorkableItem.m_stages > 1) ? ic.WorkableItem.m_stages : 8;
                    int cps = 1;
                    int prog = 0;
                    int subProg = 0;
                    object srcObj = (ic.ServerWorkable != null) ? (object)ic.ServerWorkable : (object)ic.ClientWorkable;
                    object oCps = GetField(srcObj, "m_chopsPerSlice");
                    if (oCps is int && (int)oCps > 0) cps = (int)oCps;
                    object oProg = GetField(srcObj, "m_progress");
                    if (oProg is int) prog = (int)oProg;
                    object oSub = GetField(srcObj, "m_subProgress");
                    if (oSub is int) subProg = (int)oSub;
                    float denom = Mathf.Max((float)(cps * (stages - 1)), 1f);
                    float fullProgress = Mathf.Clamp01((float)(prog * cps + subProg) / denom);
                    w.Key("work_progress"); w.Value(fullProgress);
                    w.Key("work_stages"); w.Value(stages);
                    w.Key("chops_per_slice"); w.Value(cps);
                }
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteItem(JsonWriter w, GameObject item)
        {
            w.BeginObject();
            w.Key("id"); w.Value(item.GetInstanceID());
            w.Key("name"); w.Value(CleanName(item.name));
            w.Key("kind"); w.Value(ClassifyItem(item));
            w.Key("is_plate"); w.Value(item.GetComponent<Plate>() != null);
            w.Key("is_dirty_stack"); w.Value(item.GetComponent<DirtyPlateStack>() != null);
            w.Key("is_clean_stack"); w.Value(item.GetComponent<CleanPlateStack>() != null);
            w.Key("is_utensil"); w.Value(item.GetComponent<CookableContainer>() != null || item.GetComponent<MixableContainer>() != null);
            w.Key("is_extinguisher"); w.Value(item.GetComponent<FireExtinguishSpray>() != null);
            w.Key("is_prep_container"); w.Value(item.GetComponent<PreparationContainer>() != null);
            w.Key("is_cookable_prep"); w.Value(item.GetComponent<CookablePreparationContainer>() != null);
            w.Key("is_throwable"); w.Value(CanObjectBeThrown(item));
            w.Key("is_workable"); w.Value(item.GetComponent<WorkableItem>() != null);
            WriteUtensilCookMixFields(w, item.GetComponent<ServerCookingHandler>(), item.GetComponent<ServerMixingHandler>());
            string ordNode = GetOrderNodeName(item);
            if (ordNode != null) { w.Key("order_node"); w.Value(ordNode); }
            w.Key("pos"); WriteVec3(w, item.transform.position);
            w.Key("contents"); WriteContents(w, item);
            w.EndObject();
        }

        private static string ClassifyItem(GameObject go)
        {
            if (go.GetComponent<DirtyPlateStack>() != null) return "dirty_plate_stack";
            if (go.GetComponent<CleanPlateStack>() != null) return "clean_plate_stack";
            if (go.GetComponent<Plate>() != null) return "plate";
            if (go.GetComponent<CookableContainer>() != null || go.GetComponent<MixableContainer>() != null) return "utensil";
            if (go.GetComponent<CarryableItem>() != null) return "carryable";
            return "object";
        }

        private static string GetOrderNodeName(GameObject go)
        {
            if (go == null) return null;
            try
            {
                GameObject cur = go;
                for (int guard = 0; guard < 5 && cur != null; guard++)
                {
                    PreparationContainer pc = cur.GetComponent<PreparationContainer>();
                    if (pc != null && pc.m_ingredientOrderNode != null)
                        return pc.m_ingredientOrderNode.name;
                    IngredientPropertiesComponent ipc = cur.GetComponent<IngredientPropertiesComponent>();
                    if (ipc != null)
                    {
                        UnityEngine.Object on = GetField(ipc, "m_ingredientOrderNode") as UnityEngine.Object;
                        if (on != null) return on.name;
                    }
                    WorkableItem wi = cur.GetComponent<WorkableItem>();
                    if (wi == null || wi.GetNextPrefab() == null) break;
                    cur = wi.GetNextPrefab();
                }
            }
            catch { }
            return null;
        }

        private static void WriteContents(JsonWriter w, GameObject container)
        {
            AssembledDefinitionNode[] contents = null;
            try
            {
                IIngredientContents ic = container.RequestInterface<IIngredientContents>();
                if (ic != null) contents = ic.GetContents();
            }
            catch { }
            if (contents == null) { w.Null(); return; }
            w.BeginArray();
            for (int i = 0; i < contents.Length; i++)
                WriteNode(w, contents[i]);
            w.EndArray();
        }

        private static void WriteNode(JsonWriter w, AssembledDefinitionNode node)
        {
            if (node == null || node is NullAssembledNode) { w.Null(); return; }
            IngredientAssembledNode ing = node as IngredientAssembledNode;
            if (ing != null)
            {
                w.BeginObject();
                w.Key("kind"); w.Value("ingredient");
                object orderNode = GetField(ing, "m_ingriedientOrderNode"); // [sic] game's typo
                UnityEngine.Object uo = orderNode as UnityEngine.Object;
                w.Key("name"); w.Value(uo != null ? uo.name : null);
                w.EndObject();
                return;
            }
            ItemAssembledNode item = node as ItemAssembledNode;
            if (item != null)
            {
                w.BeginObject();
                w.Key("kind"); w.Value("item");
                w.Key("name"); w.Value(item.m_itemOrderNode != null ? item.m_itemOrderNode.name : null);
                w.EndObject();
                return;
            }
            // composite and anything else: emit type + cooking/mixing step & progress + children
            w.BeginObject();
            w.Key("kind"); w.Value(node.GetType().Name);
            CookedCompositeAssembledNode ccan = node as CookedCompositeAssembledNode;
            if (ccan != null)
            {
                w.Key("cooking_step"); w.Value(ccan.m_cookingStep != null ? ccan.m_cookingStep.name : null);
                w.Key("progress"); w.Value(GetCachedEnumName(_cookProgNames, ccan.m_progress));
            }
            MixedCompositeAssembledNode mcan = node as MixedCompositeAssembledNode;
            if (mcan != null)
            {
                w.Key("cooking_step"); w.Value("Mixer");
                w.Key("progress"); w.Value(GetCachedEnumName(_mixProgNames, mcan.m_progress));
            }
            w.Key("children");
            w.BeginArray();
            foreach (AssembledDefinitionNode child in node)
                WriteNode(w, child);
            w.EndArray();
            w.EndObject();
        }
    }
}
