using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Server-authoritative action legality masks (ComputeStationMasks, ComputeItemMasks, ComputeRawMoveOk), ghost/stacked item filters, and chef teleport/incapacitation state queries.
    /// </summary>
    public static partial class StateExtractor
    {
        /// <summary>8-direction RAW_MOVE safety bitmask (bit i = world dir i+1: N, NE, E, SE, S, SW, W, NW). 0xFF while piloting.</summary>
        private static int ComputeRawMoveOk(GameObject pgo, bool isPiloting)
        {
            if (pgo == null || isPiloting) return 0xFF;
            int bits = 0;
            Vector3 pos = pgo.transform.position;
            int lm, om;
            GetPhysicsMasks(out lm, out om);
            bool onSinking = IsPointOnSinkingFloor(pos, lm);
            float exactFy0;
            bool onLedgeLip = (!onSinking && !TryGetFloorY(pos, pos.y, lm, out exactFy0));
            float fy; Vector2 tv;
            byte fl = ProbeCellFast(pos, pos.y, lm, om, out fy, out tv);
            tv = SkillExecutor.GetLiveChefTravelatorVel(pgo, ((fl & 16) != 0) ? tv : Vector2.zero);
            bool hasTrav = (!onSinking && tv.sqrMagnitude > 0.25f);
            PlayerControls pc = hasTrav ? pgo.GetComponent<PlayerControls>() : null;
            float runSpd = (pc != null && pc.Movement != null) ? Mathf.Max(pc.Movement.RunSpeed, 1f) : 5.0f;
            for (int i = 0; i < 8; i++)
            {
                float ang = i * 45f * Mathf.Deg2Rad;
                Vector3 dir = new Vector3(Mathf.Sin(ang), 0f, Mathf.Cos(ang));
                bool ok = true;
                try
                {
                    if (onSinking)
                        ok = SkillExecutor.IsSafeEscapeFromSinkingPublic(pos, dir, lm, om);
                    else if (onLedgeLip)
                    {
                        Vector3 recPt = new Vector3(pos.x + dir.x * 0.45f, pos.y, pos.z + dir.z * 0.45f);
                        float rFy;
                        ok = TryGetFloorY(recPt, pos.y, lm, out rFy) &&
                             rFy >= pos.y - 0.55f &&
                             !HasSolidObstacleAtPublic(recPt, rFy, om) &&
                             !IsPointOpenChasm(new Vector3(recPt.x, rFy, recPt.z), rFy, lm, om);
                    }
                    else if (hasTrav)
                        ok = SkillExecutor.IsSafeTravelatorRawMove(pos, dir, tv, runSpd, pgo);
                    else
                        ok = SkillExecutor.IsSafeStepDirection(pos, dir, true, pgo);
                }
                catch { ok = true; }
                if (ok) bits |= (1 << i);
            }
            return bits;
        }

        public static bool IsChefTeleporting(GameObject pgo)
        {
            if (pgo == null) return false;
            try
            {
                ServerTeleportablePlayer stp = pgo.GetComponent<ServerTeleportablePlayer>();
                if (stp != null && stp.IsTeleporting()) return true;
                ClientTeleportablePlayer ctp = pgo.GetComponent<ClientTeleportablePlayer>();
                if (ctp != null && ctp.IsTeleporting()) return true;
            }
            catch { }
            return false;
        }

        public static bool IsChefIncapacitated(GameObject pgo)
        {
            if (pgo == null) return false;
            if (IsChefTeleporting(pgo)) return false;
            // Engine-authoritative respawn state: ClientPlayerRespawnBehaviour.DeactivateAndMove() teleports
            // the invisible chef (Collider.enabled=false) back to spawn y=0 while retaining large downward vy
            // before RunSpawnAtSpawnPoint() finishes. Checking m_bRespawning / IsRespawning prevents false
            // recovery frames (double-counted falls & bogus is_piloting=true).
            PlayerControls pc = pgo.GetComponent<PlayerControls>();
            if (pc != null && pc.m_bRespawning) return true;
            ClientPlayerRespawnBehaviour cprb = pgo.GetComponent<ClientPlayerRespawnBehaviour>();
            if (cprb != null && cprb.IsRespawning) return true;
            Vector3 p = pgo.transform.position;
            if (!float.IsNaN(_sceneMinFloorY) && p.y < _sceneMinFloorY - 2.5f) return true;
            Rigidbody rb = pgo.GetComponent<Rigidbody>();
            if (rb != null && rb.velocity.y < -3.5f)
            {
                if (rb.velocity.y < -18f) return true;
                GroundCast gc = pgo.GetComponent<GroundCast>();
                bool grounded = false;
                try { grounded = (gc != null && gc.HasGroundContact()); } catch { }
                if (!grounded)
                {
                    int lm, om;
                    GetPhysicsMasks(out lm, out om);
                    // Running over/down steep arched stairs (s_wizard_3_1, s_wizard_5_5) or dropping out of
                    // elevated ceiling portals (s_wizard_school_3_4 at y=+2.35m -> 0.0m) can briefly exceed
                    // -3.5 m/s before touchdown on safe solid floor!
                    if (HasSafeFloorBeneath(p, lm, 3.0f)) return false;
                    return true;
                }
            }
            return false;
        }

        private static bool CanInteractNow(GameObject stationGo, GameObject pgo)
        {
            if (stationGo == null || pgo == null) return false;
            ServerInteractable si = stationGo.GetComponent<ServerInteractable>();
            if (si != null) return si.CanInteract(pgo);
            ClientInteractable ci = stationGo.GetComponent<ClientInteractable>();
            return ci != null && ci.CanInteract(pgo);
        }

        private static bool CanObjectBeThrown(GameObject go)
        {
            if (go == null) return false;
            ServerThrowableItem sti = go.GetComponent<ServerThrowableItem>();
            if (sti != null)
            {
                try { return sti.CanHandleThrow(null, Vector2.up); }
                catch { return false; }
            }
            return go.GetComponent<ThrowableItem>() != null;
        }

        private static bool IsGhostOrStackedItem(GameObject go)
        {
            if (go == null || !go.activeInHierarchy) return true;
            ServerPlate sp = go.GetComponent<ServerPlate>();
            if (sp != null && sp.IsReserved()) return true;
            Transform par = go.transform.parent;
            if (par != null && par.GetComponentInParent<PlateStackBase>() != null) return true;
            ServerHandlePickupReferral refP = go.GetComponent<ServerHandlePickupReferral>();
            if (refP != null && refP.enabled)
            {
                IHandlePickup rf = refP.GetHandlePickupReferree();
                if (rf is ServerRubbishBin || rf is ServerTeleportalAttachmentSender || rf is ServerTeleportalAttachmentReceiver)
                    return true;
            }
            return false;
        }

        private static int GetContainerContentsCount(GameObject go)
        {
            if (go == null) return 0;
            try
            {
                IIngredientContents ic = go.RequestInterface<IIngredientContents>();
                return ic != null ? ic.GetContentsCount() : 0;
            }
            catch { return 0; }
        }

        private static void ComputeStationMasks(CachedStationInfo st, bool hasItem, bool onFire, out int pInt, out int pWrk, out int pThr)
        {
            pInt = 0;
            pWrk = 0;
            pThr = 0;
            if (onFire || st.Go == null) return;
            PlacementContext pctx = new PlacementContext(PlacementContext.Source.Player);

            // Pre-compute station physical position ONCE for both chefs and gate with ReachFlood FIRST
            // so unreachable stations skip 100% of expensive Unity reflection / interface lookups!
            bool isPt = (st.Portal != null || st.IsLift);
            Vector3 tp = (st.IsLift && st.LiftCol != null)
                ? new Vector3(st.LiftCol.bounds.center.x, st.LiftCol.bounds.max.y, st.LiftCol.bounds.center.z)
                : ((st.Portal != null && st.Portal.m_teleportPoint != null) ? st.Portal.m_teleportPoint.position : st.Go.transform.position);
            Vector3 tpt = (st.Portal != null && st.Portal.m_teleportPoint != null) ? st.Portal.m_teleportPoint.position : st.Go.transform.position;
            float maxDyInt = (st.Portal != null) ? 1.45f : 0.82f;
            float maxDyThr = (st.Portal != null) ? 1.45f : 0.95f;
            bool sameIsland = (_reachAlias[1] == 0);
            int sharedReachInt = -1; // -1=unset, 0=false, 1=true (reused across both chefs when on the same island!)

            for (int pi = 0; pi < 2; pi++)
            {
                if (_players == null || pi >= _players.Length || _players[pi] == null) continue;
                GameObject pgo = _players[pi];
                ServerPlayerAttachmentCarrier carrier = _chefCarriers[pi];
                if (carrier == null) continue;
                GameObject held = _chefHeldObjs[pi];
                int bit = (1 << pi);

                // Fast zero-PhysX pre-filters for provably impossible (held, stationKind) pairs:
                if (held == null)
                {
                    if (st.Kind == "counter" && st.AttachStation != null && !st.AttachStation.HasItem())
                        continue;
                    if (st.Kind == "serving" || st.Kind == "bin")
                        continue;
                    if (st.Kind == "plate_slot" && !hasItem)
                        continue;
                }
                else
                {
                    // Only plain switches / pilot terminals / cannons require empty hands;
                    // teleportals (st.Portal != null, walk-through or item throw) and automatic vertical
                    // lifts (st.IsLift) MUST remain legal while carrying items!
                    if ((st.Kind == "switch_portal" && st.Portal == null && !st.IsLift) || st.Kind == "plate_slot")
                        continue;
                    if (st.Kind == "serving" && (hasItem || held.GetComponent<ServerPlate>() == null))
                        continue;
                    if (st.Kind == "washing" && held.GetComponent<DirtyPlateStack>() == null)
                        continue;
                }

                bool reachInt;
                if (sameIsland && sharedReachInt != -1)
                {
                    reachInt = (sharedReachInt == 1);
                }
                else
                {
                    reachInt = (st.Portal != null && st.AcceptsPlayer)
                        ? IsPlayerPortalReachableFor(pi, tp, true)
                        : IsReachableFor(pi, tp, isPt, -0.55f, maxDyInt);
                    if (sameIsland) sharedReachInt = reachInt ? 1 : 0;
                }

                bool canCatchThrow = false;
                bool reachThr = false;
                bool canAcceptThrowKind = (st.Portal != null && st.AcceptsItem)
                    || (!st.IsLift && (st.Kind == "counter" || st.Kind == "conveyor"
                        || st.Kind == "chopping_board" || st.Kind == "cooker_station"));
                if (canAcceptThrowKind && held != null && _chefCanThrow[pi])
                {
                    if (st.Portal != null)
                    {
                        canCatchThrow = (st.Portal.m_exitPortal != null && st.AcceptsItem);
                    }
                    else
                    {
                        ServerAttachStation sas = st.ServerAttach != null ? st.ServerAttach : st.Go.GetComponent<ServerAttachStation>();
                        if (sas != null && !sas.HasItem())
                        {
                            AttachStation ast = st.Go.GetComponent<AttachStation>();
                            if (ast == null || ast.m_canCatch)
                            {
                                try { canCatchThrow = sas.CanAttachToSelf(held, pctx); } catch { canCatchThrow = false; }
                            }
                        }
                    }
                    if (canCatchThrow)
                    {
                        if (st.Kind == "counter")
                            reachThr = IsCounterThrowReachableFor(pi, tpt, -0.55f, maxDyThr);
                        else
                            reachThr = IsThrowReachableFor(pi, tpt, -0.55f, maxDyThr)
                                || (st.Portal == null && IsCrossIslandThrowReachableFor(pi, tpt, 10.5f, -0.55f, maxDyThr));
                    }
                }
                if (!reachInt && !reachThr) continue;

                bool canInt = false;
                bool canWrk = false;
                bool canThr = false;

                try
                {
                    if (st.Portal != null)
                    {
                        bool hasExit = (st.Portal.m_exitPortal != null);
                        if (reachInt) canInt = hasExit && (st.AcceptsPlayer || (held != null && st.AcceptsItem));
                        if (reachThr && hasExit && st.AcceptsItem) canThr = true;
                    }
                    else if (st.IsLift && st.LiftCol != null)
                    {
                        // Pure physical automatic vertical elevator: chef can board (empty-handed OR carrying anything)
                        // whenever the elevator slab is currently docked on their reachable floor!
                        if (reachInt) canInt = true;
                    }
                    else if (st.Kind == "switch_portal")
                    {
                        if (reachInt && held == null)
                        {
                            ServerInteractable si = st.Go.GetComponent<ServerInteractable>();
                            if (si != null) canInt = si.CanInteract(pgo);
                            else
                            {
                                ClientInteractable ci = st.Go.GetComponent<ClientInteractable>();
                                canInt = (ci != null) ? ci.CanInteract(pgo) : true;
                            }
                        }
                    }
                    else if (st.Kind == "serving")
                    {
                        if (reachInt && held != null && held.GetComponent<ServerPlate>() != null && GetContainerContentsCount(held) > 0)
                        {
                            if (!StationHasItem(st))
                            {
                                IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(st.Go);
                                canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            }
                        }
                    }
                    else if (st.Kind == "bin")
                    {
                        if (reachInt && held != null && held.RequestInterface<IDisposalBehaviour>() != null)
                        {
                            bool isEmptyContainer = (held.GetComponent<ServerContentsDisposalBehaviour>() != null && GetContainerContentsCount(held) <= 0);
                            if (!isEmptyContainer)
                            {
                                IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(st.Go);
                                canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            }
                        }
                    }
                    else if (st.Kind == "washing")
                    {
                        if (reachInt)
                        {
                            if (held != null)
                            {
                                WashingStation ws = st.Go.GetComponent<WashingStation>();
                                canInt = (ws != null && held.GetComponent<DirtyPlateStack>() != null);
                            }
                            else
                            {
                                canWrk = CanInteractNow(st.Go, pgo);
                            }
                        }
                    }
                    else if (st.Kind == "plate_slot")
                    {
                        if (reachInt && held == null && StationHasItem(st))
                        {
                            IHandlePickup hp = PlayerControlsHelper.GetControllingPickupHandler_Server(st.Go);
                            canInt = (hp != null && hp.CanHandlePickup(carrier));
                        }
                    }
                    else if (st.Kind == "crate")
                    {
                        if (reachInt)
                        {
                            if (held == null)
                            {
                                IHandlePickup hp = PlayerControlsHelper.GetControllingPickupHandler_Server(st.Go);
                                canInt = (hp != null && hp.CanHandlePickup(carrier));
                            }
                            else if (st.AttachStation != null)
                            {
                                IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(st.Go);
                                canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            }
                        }
                    }
                    else
                    {
                        // counter, conveyor, chopping_board, cooker_station
                        if (held == null)
                        {
                            if (reachInt)
                            {
                                IHandlePickup hp = PlayerControlsHelper.GetControllingPickupHandler_Server(st.Go);
                                canInt = (hp != null && hp.CanHandlePickup(carrier));
                                if (st.Kind == "chopping_board")
                                {
                                    canWrk = CanInteractNow(st.Go, pgo);
                                }
                            }
                        }
                        else
                        {
                            if (reachInt)
                            {
                                IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(st.Go);
                                canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            }
                            if (reachThr && canCatchThrow)
                            {
                                canThr = true;
                            }
                        }
                    }
                }
                catch { }

                if (canInt) pInt |= bit;
                if (canWrk) pWrk |= bit;
                if (canThr) pThr |= bit;
            }
        }

        private static void ComputeItemMasks(GameObject go, CachedItemComps ic, Vector3 itemPos, bool heldNow, bool isFlying, string hostKind, GameObject hostGo, bool hostIsDyn, bool onFire,
            out int pInt, out int pWrk, out int pThr)
        {
            pInt = 0;
            pWrk = 0;
            pThr = 0;
            if (heldNow || isFlying || onFire || go == null || hostKind == "bin") return;
            PlacementContext pctx = new PlacementContext(PlacementContext.Source.Player);

            bool sameIsland = (_reachAlias[1] == 0);
            int sharedReachInt = -1;
            for (int pi = 0; pi < 2; pi++)
            {
                if (_players == null || pi >= _players.Length || _players[pi] == null) continue;
                GameObject pgo = _players[pi];
                ServerPlayerAttachmentCarrier carrier = _chefCarriers[pi];
                if (carrier == null) continue;
                GameObject held = _chefHeldObjs[pi];
                if (held == go) continue;
                int bit = (1 << pi);

                bool reachInt;
                if (sameIsland && sharedReachInt != -1)
                {
                    reachInt = (sharedReachInt == 1);
                }
                else
                {
                    reachInt = (hostKind == "floor") ? IsFloorItemReachableFor(pi, itemPos) : IsReachableFor(pi, itemPos);
                    if (sameIsland) sharedReachInt = reachInt ? 1 : 0;
                }
                bool reachThr = (held != null && _chefCanThrow[pi]) && IsThrowReachableFor(pi, itemPos);
                if (!reachInt && !reachThr) continue;

                bool canInt = false;
                bool canWrk = false;
                bool canThr = false;

                try
                {
                    GameObject effGo = (hostGo != null) ? hostGo : go;
                    if (held == null)
                    {
                        if (reachInt)
                        {
                            IHandlePickup hp = PlayerControlsHelper.GetControllingPickupHandler_Server(effGo);
                            if (hp == null && effGo != go) hp = PlayerControlsHelper.GetControllingPickupHandler_Server(go);
                            canInt = (hp != null && hp.CanHandlePickup(carrier));
                            if (hostKind == "chopping_board" && hostGo != null && ic.WorkableItem != null)
                            {
                                canWrk = CanInteractNow(hostGo, pgo);
                                if (!canWrk && ic.ServerWorkable != null && !ic.ServerWorkable.HasFinished())
                                {
                                    canWrk = true;
                                }
                            }
                        }
                    }
                    else
                    {
                        if (reachInt)
                        {
                            IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(effGo);
                            if (pl == null && effGo != go) pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(go);
                            canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            if (canInt && held.GetComponent<ServerPlate>() != null && GetContainerContentsCount(held) > 0)
                            {
                                // Pure physical no-op filter (symmetric with empty_container -> bin in ComputeStationMasks):
                                // Pouring a non-empty plate onto an EMPTY clean plate on a stationary surface just swaps
                                // which identical plate holds the dish (causing infinite plate-to-plate ping-pong).
                                // Strictly preserve: (a) non-empty -> non-empty merging (cnt > 0 -> cnt > 0), and
                                // (b) pouring onto an empty plate riding a moving shuttle (`hostIsDyn`) or `conveyor`.
                                bool targetIsEmptyCleanPlate = false;
                                if (ic.ServerPlate != null)
                                {
                                    targetIsEmptyCleanPlate = (GetContainerContentsCount(go) <= 0);
                                }
                                else if (ic.CleanStack != null)
                                {
                                    GameObject topPl = ic.ServerStack != null ? ic.ServerStack.InspectTopOfStack() : null;
                                    targetIsEmptyCleanPlate = (topPl == null || GetContainerContentsCount(topPl) <= 0);
                                }
                                bool targetOnMover = hostIsDyn || (hostKind == "conveyor");
                                if (targetIsEmptyCleanPlate && !targetOnMover)
                                {
                                    canInt = false;
                                }
                            }
                        }
                        if (reachThr)
                        {
                            ICatchable catchable = held.RequestInterface<ICatchable>();
                            if (catchable != null)
                            {
                                IHandleCatch catcher = ic.Catcher;
                                if (catcher == null && ic.CleanStack != null)
                                {
                                    GameObject top = ic.ServerStack != null ? ic.ServerStack.InspectTopOfStack() : null;
                                    if (top != null) catcher = top.RequestInterface<IHandleCatch>();
                                }
                                if (catcher != null)
                                {
                                    canThr = catcher.CanHandleCatch(catchable, Vector2.up);
                                }
                            }
                        }
                    }
                }
                catch { }

                if (canInt) pInt |= bit;
                if (canWrk) pWrk |= bit;
                if (canThr) pThr |= bit;
            }
        }
    }
}
