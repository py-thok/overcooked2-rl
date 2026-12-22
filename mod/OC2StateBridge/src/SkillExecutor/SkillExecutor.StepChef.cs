using System;
using System.Collections.Generic;
using System.Text;
using BepInEx.Logging;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Per-chef macro skill execution state machine (WAIT, RAW_MOVE & platform piloting, automatic lifts, teleportals, THROW_AT, WORK, close-range servo) and native target/highlight helpers.
    /// </summary>
    public static partial class SkillExecutor
    {
        private static void StepChef(int idx, GameObject[] players, float dt)
        {
            ChefTask t = _tasks[idx];
            if (players == null || idx >= players.Length || players[idx] == null)
            {
                if (t.Phase != 3) { t.Status = "invalid"; t.Phase = 3; t.EarlyStopTrigger = true; }
                return;
            }
            GameObject pgo = players[idx];
            PlayerControls pc = pgo.GetComponent<PlayerControls>();
            if (t.Phase == 3)
            {
                ApplyIdleSurvivalOrStop(idx, pgo, pc);
                return;
            }

            GameObject mate = (players.Length > 1 && players[1 - idx] != null) ? players[1 - idx] : null;
            t.Elapsed += dt;
            if (dt > 0.005f)
            {
                Vector3 dWorld = pgo.transform.position - t.PrevPos;
                dWorld.y = 0f;
                t.WorldVelXZ = (dWorld.sqrMagnitude < 6.25f) ? (dWorld / dt) : Vector3.zero;
            }

            // Chef fell off the kitchen (chasm / void / river) and is waiting for the native respawn:
            // release all inputs and become a passive WAIT WITHOUT early-stopping (otherwise every macro step
            // of BOTH chefs collapses to a single 0.08s frame for the whole multi-second fall).
            if (StateExtractor.IsChefIncapacitated(pgo))
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                t.Status = "falling";
                t.Phase = 3;
                return;
            }

            // OP_WAIT (with pure-geometry survival reflex against fast travelators & sinking bridges!)
            if (t.Op == OP_WAIT)
            {
                t.PrevPos = pgo.transform.position;
                ApplyIdleSurvivalOrStop(idx, pgo, pc);
                t.Status = "done";
                return;
            }

            // OP_RAW_MOVE (supports normal walking AND piloting moving platforms!)
            if (t.Op == OP_RAW_MOVE)
            {
                t.PrevPos = pgo.transform.position;
                float mag = Mathf.Sqrt(t.RawDx * t.RawDx + t.RawDz * t.RawDz);
                float mx = mag > 1e-4f ? (t.RawDx / mag) : 0f;
                float mz = mag > 1e-4f ? (t.RawDz / mag) : 0f;
                // When walking on foot (NOT piloting a moving platform/cannon), enforce the exact same pure-geometry
                // cliff guard, momentum brake, and scaled travelator feedforward as NavigateToward!
                bool isPiloting = (pc != null && !pc.enabled && !StateExtractor.IsChefTeleporting(pgo) && !StateExtractor.IsChefIncapacitated(pgo));
                if (!isPiloting)
                {
                    if (mag > 1e-4f)
                    {
                        float rmx, rmz;
                        if (!ChooseSafeMove(pgo, t, new Vector3(mx, 0f, mz), true, false, true, out rmx, out rmz))
                        {
                            StopStalled(idx, t);
                            return;
                        }
                        mx = rmx;
                        mz = rmz;
                    }
                    else
                    {
                        ApplyIdleSurvivalOrStop(idx, pgo, pc);
                        t.Status = "done";
                        return;
                    }
                }
                if (isPiloting && t.PilotedPlatObj != null && dt > 0f)
                {
                    Vector3 curP = t.PilotedPlatObj.transform.position;
                    float curR = t.PilotedPlatObj.transform.eulerAngles.y;
                    float dp = (curP - t.PlatStallRefPos).magnitude;
                    float dr = Mathf.Abs(Mathf.DeltaAngle(curR, t.PlatStallRefRotY));
                    if (dp >= 0.06f || dr >= 1.5f)
                    {
                        t.PlatStallRefPos = curP;
                        t.PlatStallRefRotY = curR;
                        t.StallTimer = 0f;
                    }
                    else
                    {
                        t.StallTimer += dt;
                        if (t.StallTimer >= 0.24f)
                        {
                            // Rail end-stop reached: complete cleanly ("done"; ComputeChanged reports changed=false if unmoved).
                            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                            t.Status = "done";
                            t.Phase = 3;
                            t.EarlyStopTrigger = true;
                            return;
                        }
                    }
                }
                InputInjector.ApplyWorldMove(idx, mx, mz, false, false, false);
                t.Status = "moving";
                float rawDoneAt = isPiloting ? 0.78f : 0.36f;
                if (t.Elapsed >= rawDoneAt)
                {
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                return;
            }

            // If currently mid-teleport (TeleportalPlayerSender disabled PlayerControls during suction/landing):
            // NEVER treat as piloting a platform (do NOT press USE or early-stop every 0.08s)! Let the teleport finish smoothly,
            // tracking `_teleportStartPos[idx]` across macro-step boundaries so teleports straddling max_dt still finish cleanly!
            if (StateExtractor.IsChefTeleporting(pgo))
            {
                if (!_wasTeleporting[idx])
                {
                    _wasTeleporting[idx] = true;
                    _teleportStartPos[idx] = t.PrevPos;
                }
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                t.Status = "moving";
                t.StallTimer = 0f;
                t.StallRefPos = pgo.transform.position;
                return;
            }
            if (_wasTeleporting[idx])
            {
                _wasTeleporting[idx] = false;
                Vector3 landPos = pgo.transform.position;
                if ((landPos - _teleportStartPos[idx]).XZ().magnitude > 2.5f || Mathf.Abs(landPos.y - _teleportStartPos[idx].y) > 1.2f)
                {
                    bool isPlPt = (t.TargetObj != null && t.TargetObj.GetComponent<TeleportalPlayerSender>() != null);
                    t.PrevPos = landPos;
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                    t.Status = (t.Op == OP_INTERACT && isPlPt) ? "done" : "moving";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                    return;
                }
            }

            // If currently piloting a moving platform / cannon and given a new INTERACT/WORK/THROW target, exit session first!
            if (pc != null && !pc.enabled)
            {
                if (t.Phase == 0)
                {
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                    t.Phase = 1;
                    t.SettleFrames = (EnvControl.SkillTimeScale >= 1.8f) ? 2 : 3;
                    return;
                }
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                if (--t.SettleFrames <= 0)
                {
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                return;
            }

            // Settle phase after firing PICKUP / THROW (2 micro-frames = 0.08s so Server processes event before snapshot!)
            if (t.Phase == 1)
            {
                ApplyIdleSurvivalOrStop(idx, pgo, pc);
                if (--t.SettleFrames <= 0)
                {
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                return;
            }

            // Validate target still exists (note: for WORK on chopping board, item destruction means CHOPPING FINISHED!)
            if (t.TargetObj == null || !t.TargetObj.activeInHierarchy)
            {
                if (t.Op == OP_WORK && t.EverWorked)
                {
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                else
                {
                    t.Status = "invalid";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                return;
            }

            Vector3 pPos = pgo.transform.position;
            if (t.Op == OP_INTERACT && StateExtractor.IsLiftId(t.TargetId))
            {
                // Pure-physics automatic vertical elevator ride: walk onto the lift slab center and hold steady
                // until carried to the other elevation (>=0.85m vertical travel AND lift has settled, |vy| < 0.25 m/s).
                Vector3 liftPos = StateExtractor.GetLiftSurfacePosById(t.TargetId, t.TargetObj);
                float vyLift = (t.Elapsed > 0.05f && dt > 1e-4f) ? Mathf.Abs(pPos.y - t.PrevPos.y) / dt : 99f;
                t.PrevPos = pPos;
                Vector3 toLift = liftPos - pPos;
                toLift.y = 0f;
                float dLift = toLift.magnitude;
                float dyLift = Mathf.Abs(liftPos.y - pPos.y);
                if (t.Elapsed >= 0.08f && Mathf.Abs(pPos.y - _activeLiftOriginY[idx]) >= 0.85f && dyLift <= 0.65f && vyLift < 0.25f)
                {
                    _activeLiftTid[idx] = 0;
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                    return;
                }
                if (dLift <= 0.75f && dyLift <= 0.65f)
                {
                    // Standing safely on the elevator slab — hold position & wait for lift motion (never stall!)
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                    t.StallTimer = 0f;
                    t.StallRefPos = pPos;
                    return;
                }
                if (dyLift > 0.80f && dLift > 0.85f)
                {
                    // Elevator already departed to the other floor before we boarded -> abort cleanly!
                    StopStalled(idx, t);
                    return;
                }
                if (dLift <= 1.35f && dyLift <= 0.65f)
                {
                    Vector3 lDir = dLift > 1e-3f ? (toLift / dLift) : pgo.transform.forward;
                    float lmx, lmz;
                    if (!ChooseSafeMove(pgo, t, lDir, true, false, false, out lmx, out lmz))
                    {
                        StopStalled(idx, t);
                        return;
                    }
                    InputInjector.ApplyWorldMove(idx, lmx, lmz, false, false, false);
                    CheckStall(t, pPos, dt);
                    return;
                }
                NavigateToward(idx, t, pgo, pc, liftPos, mate, dt, false, true);
                return;
            }

            if (t.Op == OP_INTERACT && StateExtractor.IsPilotPlatformId(t.TargetId))
            {
                // Pure-physics moving platform boarding (e.g. MovingPlatform2 station-less PilotMovement rafts):
                // walk safely onto the nearest open interior floor spot on the platform and complete ("done")
                // once standing solidly on the platform (curGid == TargetId & within 0.85m of safe boardPos).
                int curPlatGid; Vector2 curPlatVel;
                StateExtractor.GetChefFloorMotion(pgo, out curPlatGid, out curPlatVel);
                Vector3 boardPos = StateExtractor.GetPilotPlatformBoardPos(t.TargetId, pPos, t.TargetObj);
                Vector3 toPlat = boardPos - pPos;
                toPlat.y = 0f;
                float dPlat = toPlat.magnitude;
                float dyPlat = Mathf.Abs(boardPos.y - pPos.y);
                if (curPlatGid == t.TargetId && dPlat <= 0.85f && dyPlat <= 0.65f)
                {
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                    return;
                }
                if (dPlat <= 1.35f && dyPlat <= 0.65f)
                {
                    Vector3 pDir = dPlat > 1e-3f ? (toPlat / dPlat) : pgo.transform.forward;
                    float pmx, pmz;
                    if (!ChooseSafeMove(pgo, t, pDir, true, false, false, out pmx, out pmz))
                    {
                        StopStalled(idx, t);
                        return;
                    }
                    InputInjector.ApplyWorldMove(idx, pmx, pmz, false, false, false);
                    CheckStall(t, pPos, dt);
                    return;
                }
                NavigateToward(idx, t, pgo, pc, boardPos, mate, dt, false, true);
                return;
            }

            Teleportal tpComp = t.TargetObj.GetComponent<Teleportal>();
            bool isPlayerPortal = (tpComp != null && t.TargetObj.GetComponent<TeleportalPlayerSender>() != null);
            bool isPortalTarget = (tpComp != null);

            // Detect player teleportation (walked into TeleportalPlayerSender):
            // - If the skill's target WAS the portal, the skill is complete ("done").
            // - If we auto-routed through a portal toward a remote target (e.g. upper-balcony serving),
            //   end this macro-step as "moving" so StateExtractor refreshes _reachCells on the destination floor
            //   while commitment keeps the chef seamlessly heading to the target!
            if (t.Elapsed > 0.01f && (pPos - t.PrevPos).XZ().magnitude > 2.5f)
            {
                t.PrevPos = pPos;
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                t.Status = (t.Op == OP_INTERACT && isPlayerPortal) ? "done" : "moving";
                t.Phase = 3;
                t.EarlyStopTrigger = true;
                return;
            }
            t.PrevPos = pPos;

            Vector3 tgtPos = (tpComp != null && tpComp.m_teleportPoint != null)
                ? tpComp.m_teleportPoint.position
                : t.TargetObj.transform.position;
            Vector3 toTgt = tgtPos - pPos;
            toTgt.y = 0f;
            float distXZ = toTgt.magnitude;
            float dySigned = tgtPos.y - pPos.y;
            float dyTgt = Mathf.Abs(dySigned);

            // Player teleportal target (explicit OR auto-routed portal hop toward a remote island/balcony target!):
            // walk INTO m_teleportPoint (+1.0m above floor!) rather than stopping at 1.48m to press PICKUP!
            Vector3 portalWalkPos = tgtPos;
            bool walkIntoPortalNow = (t.Op == OP_INTERACT && isPlayerPortal);
            if (!walkIntoPortalNow && t.Op != OP_THROW_AT && !isPortalTarget)
            {
                GameObject routePortalGo;
                Vector3 routePortalPos;
                if (StateExtractor.TryGetPortalToGoal(idx, tgtPos, false, out routePortalGo, out routePortalPos))
                {
                    walkIntoPortalNow = true;
                    portalWalkPos = routePortalPos;
                }
            }
            if (walkIntoPortalNow)
            {
                Vector3 toPt = portalWalkPos - pPos;
                toPt.y = 0f;
                float distPt = toPt.magnitude;
                float dyPt = portalWalkPos.y - pPos.y;
                if (distPt <= 1.35f && dyPt >= -0.45f && dyPt <= 1.45f)
                {
                    Vector3 pDir = distPt > 1e-3f ? (toPt / distPt) : pgo.transform.forward;
                    float pmx, pmz;
                    if (!ChooseSafeMove(pgo, t, pDir, true, false, false, out pmx, out pmz))
                    {
                        StopStalled(idx, t);
                        return;
                    }
                    InputInjector.ApplyWorldMove(idx, pmx, pmz, false, false, false);
                    CheckStall(t, pPos, dt);
                    return;
                }
                NavigateToward(idx, t, pgo, pc, portalWalkPos, mate, dt, true, true);
                return;
            }

            // Check completion for WORK
            if (t.Op == OP_WORK && t.EverWorked)
            {
                bool workDone = false;
                // Chopped item finished or replaced on board (check ServerAttachStation first to avoid client sync lag)
                ServerWorkableItem swi = t.TargetObj.GetComponent<ServerWorkableItem>();
                ServerAttachStation sas = t.TargetObj.GetComponent<ServerAttachStation>();
                ClientAttachStation cas = t.TargetObj.GetComponent<ClientAttachStation>();
                if (swi != null && swi.HasFinished()) workDone = true;
                else if ((sas != null || cas != null) && t.TargetObj.GetComponent<Workstation>() != null)
                {
                    GameObject onBoard = (sas != null) ? sas.InspectItem() : cas.InspectItem();
                    if (onBoard == null || onBoard.GetComponent<WorkableItem>() == null) workDone = true;
                }
                // Sink plate count dropped
                if (t.InitSinkDirty > 0 && ReadTargetSinkDirty(t.TargetObj) < t.InitSinkDirty) workDone = true;
                // Fire extinguished
                if (t.InitFireLit && !ReadTargetFireLit(t.TargetObj)) workDone = true;

                if (workDone)
                {
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                    return;
                }
            }

            // ---- OP_THROW_AT ----
            if (t.Op == OP_THROW_AT)
            {
                if (t.Phase == 2)
                {
                    // Frame 2 of throw: release USE -> Update_Throw triggers on justReleased!
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                    t.AimingThrow = false;
                    t.Phase = 1;
                    t.SettleFrames = (EnvControl.SkillTimeScale >= 1.8f) ? 2 : 3;
                    return;
                }
                // v4.6 real parabola throw range (measured ~6.8m counter / ~7.35m floor):
                // Release immediately when <=6.2m with clear LOS, at 6.2-7.6m once at the bank edge,
                // OR for cross-island bank-landing throws (6.6-18.0m) as soon as live ballistic touchdown lands on mate's island!
                bool targetIsPlainCounter = (t.TargetObj.GetComponent<AttachStation>() != null
                    && t.TargetObj.GetComponent<Workstation>() == null
                    && t.TargetObj.GetComponent<CookingStation>() == null
                    && t.TargetObj.GetComponent<TeleportalAttachmentSender>() == null
                    && t.TargetObj.GetComponent<ConveyorStation>() == null);
                Vector3 throwStand;
                bool hasReachStand = StateExtractor.TryFindThrowStand(idx, pPos, tgtPos, out throwStand, targetIsPlainCounter);
                Vector3 dirToTgt = distXZ > 1e-3f ? (toTgt / distXZ) : pgo.transform.forward;
                bool atBankEdge = (distXZ > 2.0f) && !IsSafeStepDirection(pPos, dirToTgt, false, pgo);
                bool atBestBank = (!hasReachStand) || ((throwStand - pPos).XZ().magnitude <= 0.85f) || atBankEdge;
                bool normalThrow = (dyTgt < 1.2f && HasClearThrowLOS(pPos, tgtPos)) && (
                    (distXZ >= 1.1f && distXZ <= 6.2f) ||
                    (distXZ > 6.2f && distXZ <= 7.6f && atBestBank)
                ) && (!targetIsPlainCounter || StateExtractor.IsCounterThrowSafeAt(idx, pPos, tgtPos));
                bool crossIslandThrow = (distXZ > 6.6f && distXZ <= 18.0f && dyTgt < 1.2f)
                    && StateExtractor.IsLiveCrossIslandThrowReady(idx, pPos, tgtPos);
                bool clearThrow = normalThrow || crossIslandThrow;
                if (clearThrow || t.AimingThrow)
                {
                    int tlm, tom;
                    StateExtractor.GetPhysicsMasks(out tlm, out tom);
                    if (StateExtractor.IsPointOnSinkingFloor(pPos, tlm))
                    {
                        Vector3 escT;
                        if (TryFindSinkingEscapeDir(pPos, tlm, tom, out escT))
                        {
                            t.AimingThrow = false;
                            InputInjector.ApplyWorldMove(idx, escT.x, escT.z, false, false, false);
                            CheckStall(t, pPos, dt);
                            return;
                        }
                    }
                    else if (t.AimingThrow || IsThrowHoldSafe(pgo, pPos, tlm, tom))
                    {
                        Vector3 dir = dirToTgt;
                        float cosAng = Vector2.Dot(pgo.transform.forward.XZ().normalized, new Vector2(dir.x, dir.z));
                        if (cosAng > 0.94f)
                        {
                            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                            t.AimingThrow = true;
                            t.Phase = 2;
                            return;
                        }
                        // Turn in place toward target; AimingThrow prevents max_dt ReleaseEdgeButtons misfire!
                        InputInjector.ApplyWorldMove(idx, dir.x * 0.85f, dir.z * 0.85f, false, true, false);
                        t.AimingThrow = true;
                        return;
                    }
                }
                if (!hasReachStand) throwStand = FindThrowStandPoint(pPos, tgtPos);
                NavigateToward(idx, t, pgo, pc, throwStand, mate, dt, false, true);
                return;
            }

            // ---- OP_WORK with Fire Extinguisher on Fire (ranged spray <= 2.3m!) ----
            bool isExtinguishSpray = false;
            if (t.Op == OP_WORK && t.InitFireLit)
            {
                GameObject held = GetHeldObj(pgo);
                if (held != null && held.name.IndexOf("extinguisher", StringComparison.OrdinalIgnoreCase) >= 0)
                    isExtinguishSpray = true;
            }

            if (isExtinguishSpray && distXZ <= 2.3f && dyTgt < 1.2f)
            {
                Vector3 dir = distXZ > 1e-3f ? (toTgt / distXZ) : pgo.transform.forward;
                float cosAng = Vector3.Dot(pgo.transform.forward.XZ().normalized, new Vector2(dir.x, dir.z));
                if (cosAng > 0.85f)
                {
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                    t.EverWorked = true;
                    t.Status = "working";
                    t.StallTimer = 0f;
                    return;
                }
                InputInjector.ApplyWorldMove(idx, dir.x * 0.35f, dir.z * 0.35f, false, true, false);
                t.EverWorked = true;
                t.Status = "working";
                t.StallTimer = 0f;
                return;
            }

                // Close-Range Closed-Loop Servo (OP_INTERACT & OP_WORK)
                // Read Unity's own native proximity scan!
                if (pc != null) pc.UpdateNearbyObjects();
                GameObject heldNow = GetHeldObj(pgo);
                bool highlighted = IsTargetHighlighted(pc, t.TargetObj, t.Op, heldNow);
                bool yCloseOk = isPortalTarget
                    ? (dySigned >= -0.45f && dySigned <= 1.45f)
                    : (dySigned >= -0.55f && dySigned <= 0.85f);

                if ((highlighted || distXZ <= 1.85f) && yCloseOk)
                {
                    Vector3 dir = distXZ > 1e-3f ? (toTgt / distXZ) : pgo.transform.forward;
                    float cosAng = Vector3.Dot(pgo.transform.forward.XZ().normalized, new Vector2(dir.x, dir.z));

                    // Already interacting with this station/item during WORK? Just keep holding USE!
                    if (t.Op == OP_WORK && pc != null && pc.GetCurrentlyInteracting() != null &&
                        IsSameOrRelated(pc.GetCurrentlyInteracting().gameObject, t.TargetObj))
                    {
                        InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                        t.EverWorked = true;
                        t.Status = "working";
                        t.StallTimer = 0f;
                        return;
                    }

                    // Never allow blind fallbackClose when holding an item (must match native m_iHandlePlacement!),
                    // on multi-tile ClientPlateStation (serving), OR when Unity is already highlighting a DIFFERENT pickup object!
                    bool isServing = (t.TargetObj.GetComponent<ClientPlateStation>() != null);
                    bool otherPickupLit = (pc != null && pc.CurrentInteractionObjects != null &&
                        (pc.CurrentInteractionObjects.m_TheOriginalHandlePickup != null ||
                         pc.CurrentInteractionObjects.m_iHandlePickup != null));
                    bool fallbackClose = (!highlighted && !isServing && !otherPickupLit && heldNow == null &&
                        distXZ <= 1.05f && cosAng > 0.96f && t.Elapsed > 0.32f);
                    if (highlighted || fallbackClose)
                    {
                        if (t.Op == OP_INTERACT)
                        {
                            bool useBtn = ShouldUseButtonForInteract(t.TargetObj, heldNow);
                            // Brake 1 frame if still moving fast in WORLD frame (rv + liveTv > 1.8 m/s).
                            Rigidbody rb = pgo.GetComponent<Rigidbody>();
                            if (rb != null)
                            {
                                Vector2 liveTvI = GetLiveChefTravelatorVel(pgo, Vector2.zero);
                                float wx = rb.velocity.x + liveTvI.x;
                                float wz = rb.velocity.z + liveTvI.y;
                                if ((wx * wx + wz * wz) > 3.24f && t.Elapsed < _maxDt - 0.16f)
                                {
                                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                                    t.StallTimer = 0f;
                                    return;
                                }
                            }
                            // Respect Overcooked! 2's native m_pickupDelay (0.5s) when empty-handed & picking up!
                            if (!useBtn && heldNow == null && IsPickupOnCooldown(pgo))
                            {
                                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                                t.StallTimer = 0f;
                                return;
                            }
                            InputInjector.ApplyWorldMove(idx, 0f, 0f, !useBtn, useBtn, false);
                            t.Phase = 1;
                            t.SettleFrames = (EnvControl.SkillTimeScale >= 1.8f) ? 2 : 3;
                            return;
                        }
                        else // OP_WORK
                        {
                            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                            t.EverWorked = true;
                            t.Status = "working";
                            t.StallTimer = 0f;
                            return;
                        }
                    }

                    // Close but not yet highlighted/aligned -> unified ChooseSafeMove servo.
                    float smx, smz;
                    if (!ChooseSafeMove(pgo, t, dir, true, false, true, out smx, out smz))
                    {
                        if (highlighted)
                        {
                            StopStalled(idx, t);
                            return;
                        }
                        // Fall through to NavigateToward (uses the same unified rollout solver with steering).
                    }
                    else
                    {
                        InputInjector.ApplyWorldMove(idx, smx, smz, false, false, false);
                        CheckStall(t, pPos, dt);
                        return;
                    }
                }

            // ---- Far-Range Live Local A* Navigation ----
            NavigateToward(idx, t, pgo, pc, tgtPos, mate, dt, true, false);
        }


        private static bool IsSameOrRelated(GameObject a, GameObject b)
        {
            if (a == null || b == null) return false;
            if (a == b) return true;
            if (a.transform.IsChildOf(b.transform) || b.transform.IsChildOf(a.transform)) return true;
            ServerAttachStation ssa = a.GetComponent<ServerAttachStation>();
            if (ssa != null && ssa.InspectItem() == b) return true;
            ServerAttachStation ssb = b.GetComponent<ServerAttachStation>();
            if (ssb != null && ssb.InspectItem() == a) return true;
            ClientAttachStation sa = a.GetComponent<ClientAttachStation>();
            if (sa != null && sa.InspectItem() == b) return true;
            ClientAttachStation sb = b.GetComponent<ClientAttachStation>();
            if (sb != null && sb.InspectItem() == a) return true;
            // CleanPlateStack / DirtyPlateStack referral & top-of-stack equivalence (fixes s_sushi_4_1 stall loop!).
            ClientStack sta = a.GetComponent<ClientStack>();
            if (sta != null && sta.InspectTopOfStack() == b) return true;
            ClientStack stb = b.GetComponent<ClientStack>();
            if (stb != null && stb.InspectTopOfStack() == a) return true;
            ClientHandlePlacementReferral pla = a.GetComponent<ClientHandlePlacementReferral>();
            if (pla != null)
            {
                MonoBehaviour mb = pla.GetHandlePlacementReferree() as MonoBehaviour;
                if (mb != null && (mb.gameObject == b || mb.transform.IsChildOf(b.transform) || b.transform.IsChildOf(mb.transform)))
                    return true;
            }
            ClientHandlePlacementReferral plb = b.GetComponent<ClientHandlePlacementReferral>();
            if (plb != null)
            {
                MonoBehaviour mb = plb.GetHandlePlacementReferree() as MonoBehaviour;
                if (mb != null && (mb.gameObject == a || mb.transform.IsChildOf(a.transform) || a.transform.IsChildOf(mb.transform)))
                    return true;
            }
            ClientHandlePickupReferral pka = a.GetComponent<ClientHandlePickupReferral>();
            if (pka != null)
            {
                MonoBehaviour mb = pka.GetHandlePickupReferree() as MonoBehaviour;
                if (mb != null && (mb.gameObject == b || mb.transform.IsChildOf(b.transform) || b.transform.IsChildOf(mb.transform)))
                    return true;
            }
            ClientHandlePickupReferral pkb = b.GetComponent<ClientHandlePickupReferral>();
            if (pkb != null)
            {
                MonoBehaviour mb = pkb.GetHandlePickupReferree() as MonoBehaviour;
                if (mb != null && (mb.gameObject == a || mb.transform.IsChildOf(a.transform) || a.transform.IsChildOf(mb.transform)))
                    return true;
            }
            return false;
        }

        private static bool IsTargetHighlighted(PlayerControls pc, GameObject target, int op, GameObject held)
        {
            if (pc == null || target == null) return false;
            PlayerControls.InteractionObjects objs = pc.CurrentInteractionObjects;
            if (objs == null) return false;
            if (op == OP_WORK)
            {
                return objs.m_interactable != null && IsSameOrRelated(objs.m_interactable.gameObject, target);
            }
            // Exact match to ClientPlayerControlsImpl_Default.cs L246-260!
            if (held != null)
            {
                // When carrying an item, Unity places ONLY onto m_iHandlePlacement (never m_iHandlePickup!)
                MonoBehaviour placeMb = objs.m_iHandlePlacement as MonoBehaviour;
                return placeMb != null && IsSameOrRelated(placeMb.gameObject, target);
            }
            if (ShouldUseButtonForInteract(target, null))
            {
                return objs.m_interactable != null && IsSameOrRelated(objs.m_interactable.gameObject, target);
            }
            if (objs.m_TheOriginalHandlePickup != null && IsSameOrRelated(objs.m_TheOriginalHandlePickup, target))
                return true;
            MonoBehaviour pickMb = objs.m_iHandlePickup as MonoBehaviour;
            if (pickMb != null && IsSameOrRelated(pickMb.gameObject, target))
                return true;
            if (objs.m_interactable != null && objs.m_interactable.UsePlacementButton &&
                IsSameOrRelated(objs.m_interactable.gameObject, target))
                return true;
            return false;
        }

        private static bool ShouldUseButtonForInteract(GameObject target, GameObject held)
        {
            if (target == null || held != null) return false;
            // Check SwitchStation / SessionInteractable / standalone Interactable buttons BEFORE ClientAttachStation!
            // (SwitchStation in s_sushi_4_5 / s_sushi_5_1 has BOTH ClientAttachStation and SwitchStation;
            //  standalone push-buttons in MovingPlatform4 have Interactable triggers/SwitchCosmeticDecisions without SwitchStation!)
            bool isSwitchLike = (target.GetComponent<SwitchStation>() != null ||
                target.GetComponent<ClientSessionInteractable>() != null ||
                target.GetComponent<SwitchCosmeticDecisions>() != null ||
                target.GetComponent<ToggleSwitchCosmeticDecisions>() != null);
            if (!isSwitchLike &&
                target.GetComponent<Workstation>() == null &&
                target.GetComponent<WashingStation>() == null &&
                target.GetComponent<ClientWashingStation>() == null &&
                target.GetComponent<CookingStation>() == null &&
                target.GetComponent<MixingStation>() == null &&
                target.GetComponent<Plate>() == null &&
                target.GetComponent<PhysicalAttachment>() == null)
            {
                Interactable ia = target.GetComponent<Interactable>();
                if (ia != null &&
                    (!string.IsNullOrEmpty(ia.m_onInteractStartedTrigger) ||
                     !string.IsNullOrEmpty(ia.m_onInteractEndedTrigger) ||
                     !string.IsNullOrEmpty(ia.m_onInteractImpulseTrigger)))
                {
                    isSwitchLike = true;
                }
            }
            if (isSwitchLike)
            {
                ClientInteractable ciSw = target.GetComponent<ClientInteractable>();
                if (ciSw != null) return !ciSw.UsePlacementButton;
                Interactable iaSw = target.GetComponent<Interactable>();
                return iaSw == null || !iaSw.m_usePlacementButton;
            }
            // NEVER use USE button on carryable items (plates, ingredients, utensils) or regular attach stations!
            if (target.GetComponent<ClientAttachStation>() != null) return false;
            if (target.GetComponent<Plate>() != null || target.GetComponent<PhysicalAttachment>() != null) return false;
            if (target.GetComponent(typeof(IClientHandlePickup)) != null) return false;
            return false;
        }

        private static GameObject GetHeldObj(GameObject pgo)
        {
            if (pgo == null) return null;
            ServerPlayerAttachmentCarrier sac = pgo.GetComponent<ServerPlayerAttachmentCarrier>();
            if (sac != null)
            {
                try { return sac.InspectCarriedItem(); }
                catch { }
            }
            IPlayerCarrier carrier = (IPlayerCarrier)pgo.GetComponent(typeof(IPlayerCarrier));
            if (carrier == null) return null;
            try { return carrier.InspectCarriedItem(PlayerAttachTarget.Default); }
            catch { return null; }
        }

        private static int GetHeldId(GameObject pgo)
        {
            GameObject h = GetHeldObj(pgo);
            return h != null ? h.GetInstanceID() : 0;
        }

        private static float ReadTargetWorkProgress(GameObject target)
        {
            if (target == null) return 0f;
            GameObject check = target;
            ServerAttachStation sas = target.GetComponent<ServerAttachStation>();
            if (sas != null && sas.InspectItem() != null) check = sas.InspectItem();
            else
            {
                ClientAttachStation cas = target.GetComponent<ClientAttachStation>();
                if (cas != null && cas.InspectItem() != null) check = cas.InspectItem();
            }
            ServerWorkableItem swi = check.GetComponent<ServerWorkableItem>();
            ClientWorkableItem cwi = check.GetComponent<ClientWorkableItem>();
            if (swi == null && cwi == null) return 0f;
            WorkableItem wi = check.GetComponent<WorkableItem>();
            int stages = (wi != null && wi.m_stages > 1) ? wi.m_stages : 8;
            object src = (swi != null) ? (object)swi : (object)cwi;
            int cps = 1, prog = 0, sub = 0;
            object o1 = StateExtractor.GetField(src, "m_chopsPerSlice"); if (o1 is int && (int)o1 > 0) cps = (int)o1;
            object o2 = StateExtractor.GetField(src, "m_progress"); if (o2 is int) prog = (int)o2;
            object o3 = StateExtractor.GetField(src, "m_subProgress"); if (o3 is int) sub = (int)o3;
            return Mathf.Clamp01((float)(prog * cps + sub) / Mathf.Max((float)(cps * (stages - 1)), 1f));
        }

        private static int ReadTargetSinkDirty(GameObject target)
        {
            if (target == null) return 0;
            ServerWashingStation sws = target.GetComponent<ServerWashingStation>();
            if (sws == null) return 0;
            object pc = StateExtractor.GetField(sws, "m_plateCount");
            return pc is int ? (int)pc : 0;
        }

        private static bool ReadTargetFireLit(GameObject target)
        {
            if (target == null) return false;
            ServerFlammable sf = target.GetComponent<ServerFlammable>();
            if (sf == null) sf = target.GetComponentInParent<ServerFlammable>();
            if (sf == null) return false;
            try { return sf.OnFire(); } catch { return false; }
        }
    }
}
