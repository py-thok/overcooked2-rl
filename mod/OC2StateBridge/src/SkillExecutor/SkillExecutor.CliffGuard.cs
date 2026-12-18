using System;
using System.Collections.Generic;
using System.Text;
using BepInEx.Logging;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Unified pure-geometry cliff guard, speed-proportional momentum braking, scaled travelator velocity feedforward, sinking-floor escape, idle/stalled survival reflexes, and 6.6m dash safety.
    /// </summary>
    public static partial class SkillExecutor
    {
        private static readonly float[] _steerDegs = new float[] { 30f, -30f, 60f, -60f, 85f, -85f };

        private static void ApplyIdleSurvivalOrStop(int idx, GameObject pgo, PlayerControls pc)
        {
            if (pgo == null || StateExtractor.IsChefIncapacitated(pgo) || StateExtractor.IsChefTeleporting(pgo)
                || (pc != null && !pc.enabled))
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                return;
            }
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            Vector3 pPos = pgo.transform.position;
            // 0. Momentum brake even during WAIT / stalled / Phase-1 settle so cliff-bound velocity never coasts over an edge!
            bool onSinking = StateExtractor.IsPointOnSinkingFloor(pPos, lm);
            if (!onSinking && TryApplyMomentumBrake(idx, null, pgo, pPos, lm, om, 0f))
            {
                return;
            }
            // 1. Sinking-floor escape reflex (e.g. s_space_6_2 Set 1-4): run toward the NEAREST connected solid floor!
            if (onSinking && TryEscapeSinkingFloor(idx, pPos, lm, om))
            {
                return;
            }
            // 2. Pure-geometry ledge / narrow-seam recovery reflex: if feet are hanging off an edge or balanced over a seam
            //    (!TryGetFloorY directly underfoot), step smoothly back onto the nearest exact solid floor!
            float exactHere;
            if (!StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out exactHere))
            {
                Vector3 bestBack = Vector3.zero;
                float bestBackDist = 1e9f;
                float[] probeDists = new float[] { 0.35f, 0.65f };
                for (int di = 0; di < probeDists.Length && bestBackDist > 1e8f; di++)
                {
                    float pd = probeDists[di];
                    for (int i = 0; i < 8; i++)
                    {
                        float ang = i * 45f * Mathf.Deg2Rad;
                        Vector3 bDir = new Vector3(Mathf.Sin(ang), 0f, Mathf.Cos(ang));
                        Vector3 bPt = new Vector3(pPos.x + bDir.x * pd, pPos.y, pPos.z + bDir.z * pd);
                        float bFy;
                        if (StateExtractor.TryGetFloorY(bPt, pPos.y, lm, out bFy) &&
                            Mathf.Abs(bFy - pPos.y) <= 0.65f &&
                            !StateExtractor.HasSolidObstacleAtPublic(bPt, bFy, om) &&
                            !IsOpenChasmPoint(new Vector3(bPt.x, bFy, bPt.z), bFy, lm, om))
                        {
                            bestBackDist = pd;
                            bestBack = bDir;
                            break;
                        }
                    }
                }
                if (bestBackDist < 1e8f)
                {
                    InputInjector.ApplyWorldMove(idx, bestBack.x * 0.55f, bestBack.z * 0.55f, false, false, false);
                    return;
                }
            }
            // 2b. Receding moving-floor guard (e.g. s_wizard_school_3_4 sliding stairs while WAIT):
            //     if standing on a horizontally moving floor whose trailing edge (0.40m behind motion) is already
            //     an open chasm, step smoothly with the moving floor instead of letting it slide out from underfoot!
            if (StateExtractor.HasActiveMovingFloors() || StateExtractor.HasPilotPlatforms())
            {
                int idleGid; Vector2 idleFVel;
                StateExtractor.GetChefFloorMotion(pgo, out idleGid, out idleFVel);
                float fSpd2 = idleFVel.sqrMagnitude;
                if (fSpd2 > 0.25f)
                {
                    float fMag = Mathf.Sqrt(fSpd2);
                    Vector3 fDir = new Vector3(idleFVel.x / fMag, 0f, idleFVel.y / fMag);
                    Vector3 trailPt = new Vector3(pPos.x - fDir.x * 0.45f, exactHere, pPos.z - fDir.z * 0.45f);
                    if (IsOpenChasmPoint(trailPt, exactHere, lm, om) && IsSafeStepDirection(pPos, fDir, false, pgo, true))
                    {
                        InputInjector.ApplyWorldMove(idx, fDir.x, fDir.z, false, false, false);
                        return;
                    }
                }
            }
            // 3. Travelator anti-chasm reflex (e.g. s_mine_4_3): hold position against fast belt pushing into chasm!
            float fy; Vector2 tv;
            byte fl = StateExtractor.ProbeCellFast(pPos, pPos.y, lm, om, out fy, out tv);
            tv = GetLiveChefTravelatorVel(pgo, ((fl & 16) != 0) ? tv : Vector2.zero);
            if (tv.sqrMagnitude > 1.0f)
            {
                float tmag = tv.magnitude;
                Vector3 tDir = new Vector3(tv.x / tmag, 0f, tv.y / tmag);
                if (!StateExtractor.IsTravelatorCoastSafeAhead(pPos, tv, lm, om))
                {
                    InputInjector.ApplyWorldMove(idx, -tDir.x, -tDir.z, false, false, false);
                    return;
                }
            }
            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
        }

        private static bool CheckVelChasmDanger(Vector3 pPos, float vBaseY, Vector3 velXZ, int lm, int om, int selfGid, Vector2 selfFVel)
        {
            float spdXZ = velXZ.magnitude;
            if (spdXZ <= 1.8f) return false;
            Vector3 vDir = velXZ / spdXZ;
            Vector3 vPerp = new Vector3(-vDir.z, 0f, vDir.x);
            float maxVDist = (spdXZ > 3.6f) ? 2.00f : 1.15f;
            float wallV = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, vBaseY, pPos.z), vDir, maxVDist, vBaseY, om);
            Vector3 vPt65 = new Vector3(pPos.x + vDir.x * 0.65f, vBaseY, pPos.z + vDir.z * 0.65f);
            bool vDan65 = (0.65f <= wallV) && IsOpenChasmPointMoving(vPt65, vBaseY, lm, om, selfGid, selfFVel, 0.16f);
            float vStepY = vBaseY;
            float vFy65;
            if (!vDan65 && StateExtractor.TryGetFloorY(vPt65, vBaseY, lm, out vFy65) && Mathf.Abs(vFy65 - vBaseY) <= 0.80f)
                vStepY = vFy65;
            bool velDanger = vDan65 ||
                ((1.15f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 1.15f, vStepY, pPos.z + vDir.z * 1.15f), vStepY, lm, om, selfGid, selfFVel, 0.22f)) ||
                ((0.85f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 0.85f + vPerp.x * 0.26f, vStepY, pPos.z + vDir.z * 0.85f + vPerp.z * 0.26f), vStepY, lm, om, selfGid, selfFVel, 0.18f)) ||
                ((0.85f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 0.85f - vPerp.x * 0.26f, vStepY, pPos.z + vDir.z * 0.85f - vPerp.z * 0.26f), vStepY, lm, om, selfGid, selfFVel, 0.18f));
            if (!velDanger && spdXZ > 3.6f)
            {
                float vStepY2 = vStepY;
                float vFy115;
                Vector3 vPt115 = new Vector3(pPos.x + vDir.x * 1.15f, vStepY, pPos.z + vDir.z * 1.15f);
                if (StateExtractor.TryGetFloorY(vPt115, vStepY, lm, out vFy115) && Mathf.Abs(vFy115 - vStepY) <= 0.80f)
                    vStepY2 = vFy115;
                velDanger =
                    ((1.60f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 1.60f, vStepY2, pPos.z + vDir.z * 1.60f), vStepY2, lm, om, selfGid, selfFVel, 0.25f)) ||
                    ((2.00f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 2.00f, vStepY2, pPos.z + vDir.z * 2.00f), vStepY2, lm, om, selfGid, selfFVel, 0.28f)) ||
                    ((1.35f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 1.35f + vPerp.x * 0.26f, vStepY2, pPos.z + vDir.z * 1.35f + vPerp.z * 0.26f), vStepY2, lm, om, selfGid, selfFVel, 0.22f)) ||
                    ((1.35f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 1.35f - vPerp.x * 0.26f, vStepY2, pPos.z + vDir.z * 1.35f - vPerp.z * 0.26f), vStepY2, lm, om, selfGid, selfFVel, 0.22f));
            }
            return velDanger;
        }

        private static bool TryApplyMomentumBrake(int idx, ChefTask t, GameObject pgo, Vector3 pPos, int lm, int om, float dt)
        {
            Rigidbody navRb = pgo.GetComponent<Rigidbody>();
            if (navRb == null) return false;
            Vector3 rbVelXZ = navRb.velocity; rbVelXZ.y = 0f;
            int selfGid; Vector2 selfFVel;
            StateExtractor.GetChefFloorMotion(pgo, out selfGid, out selfFVel);

            float vBaseY = pPos.y;
            float vFy0;
            bool hasExactHere = StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out vFy0);
            if (hasExactHere) vBaseY = vFy0;
            else StateExtractor.TrySnapToFloor(pPos, lm, out vBaseY);

            // Never slam reverse brakes while mid-stride inside a narrow bridged seam (!hasExactHere)
            // if exact solid floor lies directly ahead along our current velocity (reversing mid-seam
            // suspends the capsule over shallow KillPlaneWater instead of completing the 20cm crossing!).
            if (!hasExactHere && rbVelXZ.magnitude > 1.8f)
            {
                Vector3 fwdUnit = rbVelXZ.normalized;
                float aheadFy;
                if (StateExtractor.TryGetFloorY(new Vector3(pPos.x + fwdUnit.x * 0.55f, vBaseY, pPos.z + fwdUnit.z * 0.55f), vBaseY, lm, out aheadFy) &&
                    Mathf.Abs(aheadFy - vBaseY) <= 0.65f)
                {
                    return false;
                }
            }

            Vector3 dangerVel = Vector3.zero;
            float fyT; Vector2 probeTv;
            byte flT = StateExtractor.ProbeCellFast(pPos, vBaseY, lm, om, out fyT, out probeTv);
            Vector2 liveTv = GetLiveChefTravelatorVel(pgo, ((flT & 16) != 0) ? probeTv : Vector2.zero);
            bool onLiveTrav = (liveTv.sqrMagnitude > 0.25f);
            Vector3 effVelXZ = new Vector3(rbVelXZ.x + liveTv.x, 0f, rbVelXZ.z + liveTv.y);

            if (onLiveTrav)
            {
                // On a travelator, Overcooked! 2's `rb.velocity` is ONLY self-walk velocity (not world velocity!);
                // true world velocity is `effVelXZ = rbVelXZ + liveTv`. Checking raw `rbVelXZ` alone caused a permanent
                // self-deadlock whenever counter-steering against a 5 m/s belt (rb=-6, tv=+5 -> eff=-1 m/s!).
                // Intervene ONLY on imminent edge danger (<=0.95m along true `effVelXZ`, or >6.8 m/s overspeed)
                // so NavigateToward's unit-circle turn solver cleanly negotiates 90-deg corners at 1.05m!
                // Intervene ONLY on imminent edge danger (<=1.05m along true `effVelXZ`, or >6.8 m/s overspeed)
                // so NavigateToward's unit-circle turn solver cleanly enters & negotiates 1.20m 90-deg corners
                // without reversing upstream into a stall loop before the bend!
                float eSpd = effVelXZ.magnitude;
                if (eSpd > 1.8f && !(rbVelXZ.magnitude <= 1.5f && StateExtractor.IsTravelatorCoastSafeAhead(pPos, liveTv, lm, om, 1.05f, true)))
                {
                    Vector3 eDir = effVelXZ / eSpd;
                    Vector3 ePerp = new Vector3(-eDir.z, 0f, eDir.x);
                    float checkDist = (eSpd > 6.8f) ? 2.05f : 1.05f;
                    float eWall = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, vBaseY, pPos.z), eDir, checkDist, vBaseY, om);
                    bool eDan =
                        (0.60f <= eWall && IsOpenChasmPointMoving(new Vector3(pPos.x + eDir.x * 0.60f, vBaseY, pPos.z + eDir.z * 0.60f), vBaseY, lm, om, selfGid, selfFVel, 0.14f)) ||
                        (0.95f <= eWall && IsOpenChasmPointMoving(new Vector3(pPos.x + eDir.x * 0.95f, vBaseY, pPos.z + eDir.z * 0.95f), vBaseY, lm, om, selfGid, selfFVel, 0.18f)) ||
                        (0.70f <= eWall && (
                            IsOpenChasmPointMoving(new Vector3(pPos.x + eDir.x * 0.70f + ePerp.x * 0.20f, vBaseY, pPos.z + eDir.z * 0.70f + ePerp.z * 0.20f), vBaseY, lm, om, selfGid, selfFVel, 0.16f) ||
                            IsOpenChasmPointMoving(new Vector3(pPos.x + eDir.x * 0.70f - ePerp.x * 0.20f, vBaseY, pPos.z + eDir.z * 0.70f - ePerp.z * 0.20f), vBaseY, lm, om, selfGid, selfFVel, 0.16f))) ||
                        (eSpd > 6.8f && 1.45f <= eWall && IsOpenChasmPointMoving(new Vector3(pPos.x + eDir.x * 1.45f, vBaseY, pPos.z + eDir.z * 1.45f), vBaseY, lm, om, selfGid, selfFVel, 0.22f)) ||
                        (eSpd > 6.8f && 1.95f <= eWall && IsOpenChasmPointMoving(new Vector3(pPos.x + eDir.x * 1.95f, vBaseY, pPos.z + eDir.z * 1.95f), vBaseY, lm, om, selfGid, selfFVel, 0.26f));
                    // Post-seam belt-transition brake: if crossing a 90-deg belt seam / belt exit within 0.45m with
                    // substantial counter-steering `rbVelXZ`, verify `rbVelXZ + qTv` does not catapult into an inner chasm!
                    if (!eDan && rbVelXZ.magnitude > 2.2f && 0.45f <= eWall)
                    {
                        Vector3 qSeam = new Vector3(pPos.x + eDir.x * 0.45f, vBaseY, pPos.z + eDir.z * 0.45f);
                        float qSeamFy; Vector2 qSeamTv;
                        byte qSeamFl = StateExtractor.ProbeCellFast(qSeam, vBaseY, lm, om, out qSeamFy, out qSeamTv);
                        if ((qSeamFl & 16) == 0) qSeamTv = Vector2.zero;
                        if ((qSeamTv - liveTv).sqrMagnitude > 2.25f)
                        {
                            Vector3 vPost = new Vector3(rbVelXZ.x + qSeamTv.x, 0f, rbVelXZ.z + qSeamTv.y);
                            float pSpd = vPost.magnitude;
                            if (pSpd > 2.5f)
                            {
                                Vector3 pDir = vPost / pSpd;
                                float pMax = (pSpd > 6.5f) ? 1.40f : 0.90f;
                                float pWall = StateExtractor.DistanceToSolidBarrier(new Vector3(qSeam.x, qSeamFy, qSeam.z), pDir, pMax, qSeamFy, om);
                                if ((0.45f <= pWall && IsOpenChasmPoint(new Vector3(qSeam.x + pDir.x * 0.45f, qSeamFy, qSeam.z + pDir.z * 0.45f), qSeamFy, lm, om)) ||
                                    (0.85f <= pWall && IsOpenChasmPoint(new Vector3(qSeam.x + pDir.x * 0.85f, qSeamFy, qSeam.z + pDir.z * 0.85f), qSeamFy, lm, om)) ||
                                    (pSpd > 6.5f && 1.35f <= pWall && IsOpenChasmPoint(new Vector3(qSeam.x + pDir.x * 1.35f, qSeamFy, qSeam.z + pDir.z * 1.35f), qSeamFy, lm, om)))
                                {
                                    eDan = true;
                                }
                            }
                        }
                    }
                    if (eDan)
                    {
                        // Never output +revDir on top of a co-aligned fast belt (which launched chefs at 11 m/s!).
                        // Prefer (1) zero-stick release if pure belt coast is safe, else (2) counter-belt `-tvDir`,
                        // else (3) first cliff-safe unit-circle escape heading.
                        if (rbVelXZ.magnitude > 1.5f && StateExtractor.IsTravelatorCoastSafeAhead(pPos, liveTv, lm, om, 1.35f))
                        {
                            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                        }
                        else
                        {
                            float tmag = liveTv.magnitude;
                            Vector3 negTv = new Vector3(-(liveTv.x / tmag), 0f, -(liveTv.y / tmag));
                            PlayerControls pcB = pgo.GetComponent<PlayerControls>();
                            float runSpdB = (pcB != null && pcB.Movement != null) ? Mathf.Max(pcB.Movement.RunSpeed, 1f) : 5.0f;
                            if (IsSafeEffectiveMove(pPos, negTv, liveTv, runSpdB, 1.0f, false, pgo, true))
                            {
                                InputInjector.ApplyWorldMove(idx, negTv.x, negTv.z, false, false, false);
                            }
                            else
                            {
                                Vector3 escCmd = negTv;
                                float escScale = 1.0f;
                                for (int ei = 0; ei < _steerDegs.Length; ei++)
                                {
                                    float rad = _steerDegs[ei] * Mathf.Deg2Rad;
                                    float cs = Mathf.Cos(rad), sn = Mathf.Sin(rad);
                                    Vector3 candDes = new Vector3(negTv.x * cs - negTv.z * sn, 0f, negTv.x * sn + negTv.z * cs);
                                    Vector3 cDir; float cScale;
                                    ComputeTravelatorCompensatedMove(pPos, candDes, liveTv, runSpdB, false, out cDir, out cScale, pgo, false);
                                    if (IsSafeEffectiveMove(pPos, cDir, liveTv, runSpdB, cScale, false, pgo, true))
                                    {
                                        escCmd = cDir; escScale = cScale; break;
                                    }
                                }
                                InputInjector.ApplyWorldMove(idx, escCmd.x * escScale, escCmd.z * escScale, false, false, false);
                            }
                        }
                        if (t != null && dt > 0f) CheckStall(t, pPos, dt);
                        return true;
                    }
                }
                return false;
            }
            if (rbVelXZ.magnitude > 1.8f && CheckVelChasmDanger(pPos, vBaseY, rbVelXZ, lm, om, selfGid, selfFVel))
            {
                dangerVel = rbVelXZ;
            }
            else if (t != null && selfFVel.sqrMagnitude > 0.25f)
            {
                // Galilean relative velocity wrt our own moving platform (so riding a moving platform like
                // MovingPlatform5 at 3 m/s while stationary on it has relVel=0 and NEVER false-brakes!).
                Vector3 relVelXZ = new Vector3(t.WorldVelXZ.x - selfFVel.x, 0f, t.WorldVelXZ.z - selfFVel.y);
                if (relVelXZ.magnitude > 1.8f && CheckVelChasmDanger(pPos, vBaseY, relVelXZ, lm, om, selfGid, selfFVel))
                {
                    dangerVel = relVelXZ;
                }
            }
            if (dangerVel.sqrMagnitude < 1e-4f) return false;

            Vector3 vDir = dangerVel.normalized;
            Vector3 revDir = new Vector3(-vDir.x, 0f, -vDir.z);
            float dangerSpd = dangerVel.magnitude;

            // Pure control-theory damping: in Unity CharacterController/Rigidbody ground movement, joystick input is a
            // velocity setpoint (~6 m/s within 2 frames). Slamming full -1.0 reverse thrust on a narrow 2m bridge or
            // staircase (chasm on both sides, e.g. s_wizard_school_3_4 / s_wizard_5_5) accelerates the chef straight to
            // -6 m/s toward the OPPOSITE chasm -> infinite +-6 m/s 0.48m limit-cycle ping-pong!
            // Instead:
            //   - Check if immediate chasm lies within 0.65m ahead (`immDanger`) or chef is dashing (`dangerSpd > 6.8`).
            //   - Check if `revDir` itself faces an opposite chasm within 1.25m (`revAlsoChasm`).
            //   - On normal ground without immediate edge danger (or when sandwiched between two chasms), output exact
            //     zero-velocity stop (or travelator-cancelling hover) so velocity decays cleanly to 0 in 1-2 frames!
            float wallFwd = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, vBaseY, pPos.z), vDir, 0.70f, vBaseY, om);
            bool immDanger = (0.65f <= wallFwd) && IsOpenChasmPointMoving(
                new Vector3(pPos.x + vDir.x * 0.65f, vBaseY, pPos.z + vDir.z * 0.65f), vBaseY, lm, om, selfGid, selfFVel, 0.16f);
            float wallRev = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, vBaseY, pPos.z), revDir, 1.30f, vBaseY, om);
            bool revNearChasm = (0.65f <= wallRev) && IsOpenChasmPointMoving(
                new Vector3(pPos.x + revDir.x * 0.65f, vBaseY, pPos.z + revDir.z * 0.65f), vBaseY, lm, om, selfGid, selfFVel, 0.16f);
            bool revFarChasm = revNearChasm || ((1.25f <= wallRev) && IsOpenChasmPointMoving(
                new Vector3(pPos.x + revDir.x * 1.25f, vBaseY, pPos.z + revDir.z * 1.25f), vBaseY, lm, om, selfGid, selfFVel, 0.22f));

            float fyB; Vector2 tvB;
            byte flB = StateExtractor.ProbeCellFast(pPos, vBaseY, lm, om, out fyB, out tvB);
            tvB = GetLiveChefTravelatorVel(pgo, ((flB & 16) != 0) ? tvB : Vector2.zero);
            bool hasTravB = (tvB.sqrMagnitude > 0.25f);

            if ((immDanger || dangerSpd > 6.8f) && !revFarChasm)
            {
                // True emergency edge / post-dash brake with safe runoff behind us: moderate reverse thrust avoids overshoot.
                float brakeMag = (dangerSpd > 6.8f) ? 0.85f : 0.60f;
                InputInjector.ApplyWorldMove(idx, revDir.x * brakeMag, revDir.z * brakeMag, false, false, false);
            }
            else if (hasTravB)
            {
                // On a fast travelator, counter-steer directly against the live SurfaceMovable velocity!
                float tmag = tvB.magnitude;
                InputInjector.ApplyWorldMove(idx, -(tvB.x / tmag), -(tvB.y / tmag), false, false, false);
            }
            else if (!immDanger || revFarChasm)
            {
                // Clean zero-velocity stop: arrests 6 m/s walking velocity in 1-2 frames with ZERO reverse-oscillation!
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
            }
            else
            {
                Vector3 esc = Vector3.zero;
                for (int si = 0; si < _steerDegs.Length; si++)
                {
                    float rad = _steerDegs[si] * Mathf.Deg2Rad;
                    float cs = Mathf.Cos(rad), sn = Mathf.Sin(rad);
                    Vector3 cand = new Vector3(revDir.x * cs - revDir.z * sn, 0f, revDir.x * sn + revDir.z * cs);
                    if (IsSafeStepDirection(pPos, cand, false, pgo)) { esc = cand; break; }
                }
                InputInjector.ApplyWorldMove(idx, esc.x * 0.50f, esc.z * 0.50f, false, false, false);
            }
            if (t != null && dt > 0f) CheckStall(t, pPos, dt);
            return true;
        }


        private static void StopStalled(int idx, ChefTask t)
        {
            t.Status = "stalled";
            t.Phase = 3;
            t.EarlyStopTrigger = true;
            GameObject[] pls = StateExtractor.GetPlayersCached(false);
            if (pls != null && idx >= 0 && idx < pls.Length && pls[idx] != null)
            {
                ApplyIdleSurvivalOrStop(idx, pls[idx], pls[idx].GetComponent<PlayerControls>());
            }
            else
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
            }
        }

        private static bool IsOpenChasmPoint(Vector3 pt, float refY, int lm, int om)
        {
            return StateExtractor.IsPointOpenChasm(pt, refY, lm, om);
        }

        private static bool IsOpenChasmPointMoving(Vector3 pt, float refY, int lm, int om, int selfGid, Vector2 selfFVel, float lookaheadSec)
        {
            return StateExtractor.IsPointOpenChasmMoving(pt, refY, lm, om, selfGid, selfFVel, lookaheadSec);
        }

        /// <summary>
        /// Multi-point zero-radius pure-geometry cliff guard with stepped stair/ramp height tracking
        /// and Galilean moving-floor lookahead (when animated GridManagers are in motion)!
        /// Checks centerline (0.35m, 0.50m, 0.85m, plus 1.25m & 1.50m for fast nav) + lateral shoulders (+-0.24m),
        /// advancing `curY` along continuous slopes/stairs while truncating each ray at solid barriers.
        /// </summary>
        internal static bool IsSafeStepDirection(Vector3 pPos, Vector3 dir, bool fastNav, GameObject pgo = null, bool tightCreep = false)
        {
            if (dir.x * dir.x + dir.z * dir.z < 1e-4f) return true;
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            int selfGid = 0;
            Vector2 selfFVel = Vector2.zero;
            if (pgo != null && (StateExtractor.HasActiveMovingFloors() || StateExtractor.HasPilotPlatforms()))
                StateExtractor.GetChefFloorMotion(pgo, out selfGid, out selfFVel);

            float baseY = pPos.y;
            float floorHere;
            if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out floorHere))
                baseY = floorHere;
            else
                StateExtractor.TrySnapToFloor(pPos, lm, out baseY);

            Vector3 perp = new Vector3(-dir.z, 0f, dir.x);
            float maxC = fastNav ? 1.50f : (tightCreep ? 0.55f : 0.85f);
            float maxS = fastNav ? 0.95f : (tightCreep ? 0.52f : 0.60f);
            float wallProbeMax = Mathf.Max(maxC, 0.95f);
            Vector3 wallNormalC;
            float wallC = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), dir, wallProbeMax, baseY, om, out wallNormalC);
            Vector3 pL = new Vector3(pPos.x + perp.x * 0.24f, baseY, pPos.z + perp.z * 0.24f);
            Vector3 pR = new Vector3(pPos.x - perp.x * 0.24f, baseY, pPos.z - perp.z * 0.24f);
            Vector3 wallNormalL, wallNormalR;
            float wallL = StateExtractor.DistanceToSolidBarrier(pL, dir, Mathf.Max(maxS, 0.85f), baseY, om, out wallNormalL);
            float wallR = StateExtractor.DistanceToSolidBarrier(pR, dir, Mathf.Max(maxS, 0.85f), baseY, om, out wallNormalR);
            // Pure 2D wall-slide corner guard: Overcooked! 2 normalizes EVERY non-zero move input to full runSpd (6 m/s),
            // so oblique contact with a counter/wall (center OR 0.40m capsule shoulders!) accelerates the chef tangentially
            // at 4-6 m/s along `slide = dir - dot(dir, n)*n`. Always verify >=1.20m (1.45m on moving PilotPlatforms,
            // e.g. MovingPlatform5 outer-ring counters) so corner wall-slides NEVER launch a chef off a platform rim!
            bool onPilotPlat = (selfGid != 0 && StateExtractor.IsPilotPlatformId(selfGid));
            Vector3 hitNorm = Vector3.zero;
            float hitDist = 1e9f;
            if (wallC <= wallProbeMax && wallNormalC.sqrMagnitude > 0.25f) { hitDist = wallC; hitNorm = wallNormalC; }
            if (wallL <= 0.85f && wallNormalL.sqrMagnitude > 0.25f && wallL < hitDist) { hitDist = wallL; hitNorm = wallNormalL; }
            if (wallR <= 0.85f && wallNormalR.sqrMagnitude > 0.25f && wallR < hitDist) { hitDist = wallR; hitNorm = wallNormalR; }
            if (hitNorm.sqrMagnitude > 0.25f)
            {
                float vn = dir.x * hitNorm.x + dir.z * hitNorm.z;
                if (vn < -0.15f)
                {
                    Vector3 slide = new Vector3(dir.x - vn * hitNorm.x, 0f, dir.z - vn * hitNorm.z);
                    float smag = slide.magnitude;
                    if (smag > 0.20f)
                    {
                        Vector3 sDir = slide / smag;
                        Vector3 sPerp = new Vector3(-sDir.z, 0f, sDir.x);
                        float maxSlide = (fastNav || onPilotPlat) ? 1.45f : 1.20f;
                        float slideWall = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), sDir, maxSlide, baseY, om);
                        if (0.45f <= slideWall && IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 0.45f, baseY, pPos.z + sDir.z * 0.45f), baseY, lm, om, selfGid, selfFVel, 0.16f))
                            return false;
                        if (0.65f <= slideWall && (
                            IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 0.65f + sPerp.x * 0.20f, baseY, pPos.z + sDir.z * 0.65f + sPerp.z * 0.20f), baseY, lm, om, selfGid, selfFVel, 0.18f) ||
                            IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 0.65f - sPerp.x * 0.20f, baseY, pPos.z + sDir.z * 0.65f - sPerp.z * 0.20f), baseY, lm, om, selfGid, selfFVel, 0.18f)))
                            return false;
                        if (0.85f <= slideWall && IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 0.85f, baseY, pPos.z + sDir.z * 0.85f), baseY, lm, om, selfGid, selfFVel, 0.20f))
                            return false;
                        if (1.20f <= slideWall && IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 1.20f, baseY, pPos.z + sDir.z * 1.20f), baseY, lm, om, selfGid, selfFVel, 0.22f))
                            return false;
                        if ((fastNav || onPilotPlat) && 1.45f <= slideWall && IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 1.45f, baseY, pPos.z + sDir.z * 1.45f), baseY, lm, om, selfGid, selfFVel, 0.24f))
                            return false;
                    }
                }
            }

            float curY = baseY;
            float stepFy;
            if (0.35f <= wallC)
            {
                Vector3 pt35 = new Vector3(pPos.x + dir.x * 0.35f, curY, pPos.z + dir.z * 0.35f);
                if (IsOpenChasmPointMoving(pt35, curY, lm, om, selfGid, selfFVel, 0.14f)) return false;
            }
            if (0.40f <= wallL && IsOpenChasmPointMoving(new Vector3(pL.x + dir.x * 0.40f, curY, pL.z + dir.z * 0.40f), curY, lm, om, selfGid, selfFVel, 0.14f))
                return false;
            if (0.40f <= wallR && IsOpenChasmPointMoving(new Vector3(pR.x + dir.x * 0.40f, curY, pR.z + dir.z * 0.40f), curY, lm, om, selfGid, selfFVel, 0.14f))
                return false;
            float midC = tightCreep ? 0.52f : 0.50f;
            if (midC <= wallC)
            {
                Vector3 pt50 = new Vector3(pPos.x + dir.x * midC, curY, pPos.z + dir.z * midC);
                if (IsOpenChasmPointMoving(pt50, curY, lm, om, selfGid, selfFVel, 0.18f)) return false;
                if (StateExtractor.TryGetFloorY(pt50, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                    curY = stepFy;
            }
            float midS = tightCreep ? 0.52f : 0.60f;
            if (midS <= wallL && IsOpenChasmPointMoving(new Vector3(pL.x + dir.x * midS, curY, pL.z + dir.z * midS), curY, lm, om, selfGid, selfFVel, 0.18f))
                return false;
            if (midS <= wallR && IsOpenChasmPointMoving(new Vector3(pR.x + dir.x * midS, curY, pR.z + dir.z * midS), curY, lm, om, selfGid, selfFVel, 0.18f))
                return false;
            if (tightCreep) return true;
            if (0.85f <= wallC)
            {
                Vector3 pt85 = new Vector3(pPos.x + dir.x * 0.85f, curY, pPos.z + dir.z * 0.85f);
                if (IsOpenChasmPointMoving(pt85, curY, lm, om, selfGid, selfFVel, 0.22f)) return false;
                if (StateExtractor.TryGetFloorY(pt85, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                    curY = stepFy;
            }
            if (fastNav)
            {
                if (0.95f <= wallL && IsOpenChasmPointMoving(new Vector3(pL.x + dir.x * 0.95f, curY, pL.z + dir.z * 0.95f), curY, lm, om, selfGid, selfFVel, 0.22f))
                    return false;
                if (0.95f <= wallR && IsOpenChasmPointMoving(new Vector3(pR.x + dir.x * 0.95f, curY, pR.z + dir.z * 0.95f), curY, lm, om, selfGid, selfFVel, 0.22f))
                    return false;
                if (1.25f <= wallC)
                {
                    Vector3 pt125 = new Vector3(pPos.x + dir.x * 1.25f, curY, pPos.z + dir.z * 1.25f);
                    if (IsOpenChasmPointMoving(pt125, curY, lm, om, selfGid, selfFVel, 0.24f)) return false;
                    if (StateExtractor.TryGetFloorY(pt125, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                        curY = stepFy;
                }
                if (1.50f <= wallC)
                {
                    Vector3 pt150 = new Vector3(pPos.x + dir.x * 1.50f, curY, pPos.z + dir.z * 1.50f);
                    if (IsOpenChasmPointMoving(pt150, curY, lm, om, selfGid, selfFVel, 0.26f)) return false;
                }
            }
            return true;
        }

        /// <summary>
        /// Full 6.6m x 2.2m dash safety envelope along ACTUAL physical dash direction (`fwd`, NOT `dir`!).
        /// Overcooked! 2 dash = 18 m/s x 0.30s = 5.4m + ~0.8m post-dash slide along `transform.forward`.
        /// Zero open chasms permitted anywhere in the 6.6m x 2.2m envelope; first 3.3m centerline must be walkable.
        /// </summary>
        private static bool IsSafeDashPath(Vector3 pPos, Vector3 fwdDir)
        {
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            float baseY = pPos.y;
            float f0;
            if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out f0)) baseY = f0;
            Vector3 perp = new Vector3(-fwdDir.z, 0f, fwdDir.x);
            float prevY = baseY;
            for (int step = 1; step <= 12; step++)
            {
                float d = step * 0.55f; // 0.55m .. 6.60m
                Vector3 pt = new Vector3(pPos.x + fwdDir.x * d, baseY, pPos.z + fwdDir.z * d);
                if (IsOpenChasmPoint(pt, baseY, lm, om)) return false;
                if (step <= 8)
                {
                    float fy; Vector2 tv;
                    byte fl = StateExtractor.ProbeCellFast(pt, prevY, lm, om, out fy, out tv);
                    // Pure-physics travelator dash guard: never fire an 18 m/s dash onto a fast travelator
                    // (combines to 18-23 m/s uncontrolled flight across narrow 1-tile belts!).
                    if ((fl & 16) != 0 && tv.sqrMagnitude > 1.0f) return false;
                    if (step <= 6)
                    {
                        if ((fl & 1) == 0) return false;
                        // Pure-geometry slope guard: never dash up/down steep staircases or ramps
                        // (dashing a staircase crest launches the chef airborne -> false falling / overshoot).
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
            // Measure full 3D displacement so vertical stair climbing & portal suction/landing animations
            // are recognized as genuine movement and never aborted mid-teleport!
            Vector3 moved = pPos - t.StallRefPos;
            if (moved.magnitude >= 0.14f)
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
        /// Exact live belt velocity Unity's own SurfaceMovable is currently applying to this chef (including
        /// Travelator.CalculateForPrevSurface continuity across 90-deg corners!). Zero Sim-to-Real Gap!
        /// </summary>
        internal static Vector2 GetLiveChefTravelatorVel(GameObject pgo, Vector2 fallbackTv)
        {
            if (pgo != null)
            {
                SurfaceMovable sm = pgo.GetComponent<SurfaceMovable>();
                if (sm != null)
                {
                    Vector3 sv = sm.GetVelocity();
                    if (sv.x * sv.x + sv.z * sv.z > 0.04f)
                        return new Vector2(sv.x, sv.z);
                }
            }
            return fallbackTv;
        }

        /// <summary>
        /// Single source of truth for travelator velocity feedforward with EXACT Overcooked! 2 input kinematics:
        /// PlayerControlsHelper.GetControlAxis ALWAYS normalizes any non-zero (MoveX, MoveY) to unit length
        /// (`v_cmd = 0` OR `|v_cmd| = runSpd`). Never output a tiny reverse vector to "throttle" a fast belt!
        /// Instead:
        ///   - When moving downstream with a fast belt (`dot(desired, tvDir) > 0.65` and `|tv| >= 1.8 m/s`),
        ///     COAST (`outScale = 0`, `v_res = tv`) so the chef rides the belt smoothly without overspeeding to 11 m/s
        ///     or accidentally reversing at full -runSpd!
        ///   - Otherwise solve exact ray-circle intersection `u * runSpd + tv = s * desiredDir` (`|u| = 1`) so
        ///     `.normalized` leaves `u` completely undistorted and yields exact pure velocity along `desiredDir`!
        /// </summary>
        private static void ComputeTravelatorCompensatedMove(
            Vector3 pPos, Vector3 desiredDir, Vector2 tv, float runSpd, bool verifySafe,
            out Vector3 outDir, out float outScale, GameObject pgo = null, bool preferCoast = true)
        {
            outDir = desiredDir;
            outScale = 1.0f;
            float tv2 = tv.sqrMagnitude;
            if (tv2 <= 0.04f) return;
            float tvMag = Mathf.Sqrt(tv2);
            float dDotTv = desiredDir.x * tv.x + desiredDir.z * tv.y;
            float cosBelt = dDotTv / tvMag;

            // 1. Safe straight-line travelator coasting (1.40m horizon on 5 m/s belts = ~0.28s lead so chefs switch
            //    from passive 5 m/s coast to active unit-circle 90-deg cornering cleanly before the outer chasm,
            //    while TryApplyMomentumBrake stays at <=1.05m so it never causes pre-corner stall ping-pong!).
            int lmT, omT;
            StateExtractor.GetPhysicsMasks(out lmT, out omT);
            bool liveOnBelt = (pgo == null) || (GetLiveChefTravelatorVel(pgo, Vector2.zero).sqrMagnitude > 1.0f);
            float coastHorizon = (tvMag >= 3.5f) ? 1.40f : 1.05f;
            bool trackSafe = liveOnBelt && (tvMag >= 1.8f) && StateExtractor.IsTravelatorCoastSafeAhead(pPos, tv, lmT, omT, coastHorizon, true);
            if (preferCoast && trackSafe && cosBelt > 0.25f)
            {
                outDir = Vector3.zero;
                outScale = 0f;
                return;
            }
            if (!liveOnBelt)
            {
                // Chef's feet are still on static floor (ProbeCellFast 0.24m SphereCast only grazed an adjacent
                // belt edge while SurfaceMovable.GetVelocity() == 0): walk normally onto the belt instead of
                // outputting (0,0) coast or stalling on a phantom belt!
                outDir = desiredDir;
                outScale = 1.0f;
                return;
            }

            // 2. Exact unit-circle solution: `|s * desiredDir - tv| = runSpd`, positive root `s > 0`.
            //    Never rocket-launch downstream at 10-11 m/s on top of a fast belt (`tvMag >= 2.5f && s > 7.2f`)!
            float disc = dDotTv * dDotTv + runSpd * runSpd - tv2;
            if (disc >= 0f)
            {
                float s = dDotTv + Mathf.Sqrt(disc);
                if (s > 0.25f && !(tvMag >= 2.5f && s > 7.2f))
                {
                    float ux = s * desiredDir.x - tv.x;
                    float uz = s * desiredDir.z - tv.y;
                    float um = Mathf.Sqrt(ux * ux + uz * uz);
                    if (um > 1e-3f)
                    {
                        Vector3 unitCmd = new Vector3(ux / um, 0f, uz / um);
                        if (!verifySafe || IsSafeEffectiveMove(pPos, unitCmd, tv, runSpd, 1.0f, s > 2.5f, pgo, s <= 2.35f))
                        {
                            outDir = unitCmd;
                            outScale = 1.0f;
                            return;
                        }
                    }
                }
            }
            // Fallback: coast if verified safe; if downstream cannot safely coast or accelerate, return zero-scale
            // (rejected by IsSafeEffectiveMove when !trackSafe) so NavigateToward's steering solver picks a safe
            // turning heading instead of silently reversing 180-deg backwards into an infinite stall loop!
            if (trackSafe && cosBelt > 0.25f)
            {
                outDir = Vector3.zero;
                outScale = 0f;
            }
            else if (tvMag >= 2.5f && cosBelt > 0.35f)
            {
                outDir = Vector3.zero;
                outScale = 0f;
            }
        }

        internal static bool IsSafeTravelatorRawMove(Vector3 pPos, Vector3 rawDir, Vector2 tv, float runSpd, GameObject pgo)
        {
            Vector3 compDir; float compScale;
            ComputeTravelatorCompensatedMove(pPos, rawDir, tv, runSpd, false, out compDir, out compScale, pgo, true);
            if (IsSafeEffectiveMove(pPos, compDir, tv, runSpd, compScale, true, pgo)) return true;
            if (IsSafeEffectiveMove(pPos, compDir, tv, runSpd, compScale, false, pgo, true)) return true;
            // Also test unit-circle push without coast in case coast angle grazed a cliff edge
            if (compScale < 0.5f)
            {
                ComputeTravelatorCompensatedMove(pPos, rawDir, tv, runSpd, false, out compDir, out compScale, pgo, false);
                if (IsSafeEffectiveMove(pPos, compDir, tv, runSpd, compScale, true, pgo)) return true;
            }
            return false;
        }

        private static bool IsSafeEffectiveMove(Vector3 pPos, Vector3 cmdDir, Vector2 tv, float runSpd, float cmdScale, bool fastNav, GameObject pgo = null, bool tightCreep = false)
        {
            // Exact Overcooked! 2 parity (`PlayerControlsHelper.GetControlAxis` always calls `.normalized`):
            // any non-zero move command executes at full `runSpd`; only zero command executes at 0!
            float effSpd = (cmdScale > 0.01f && cmdDir.sqrMagnitude > 1e-4f) ? runSpd : 0f;
            if (tv.sqrMagnitude > 0.25f)
            {
                if (effSpd <= 0.05f)
                {
                    int lmS, omS;
                    StateExtractor.GetPhysicsMasks(out lmS, out omS);
                    float safeH = (tv.sqrMagnitude >= 12.25f) ? 1.40f : 1.05f;
                    if (StateExtractor.IsTravelatorCoastSafeAhead(pPos, tv, lmS, omS, safeH, true))
                        return true;
                    return false;
                }
                else
                {
                    // Spatial-variation guard: `tv` is a LOCAL belt field that vanishes the moment the chef steps
                    // off the belt edge (or reverses on periodic travelators). Never command `cmdDir` directly into
                    // an adjacent side chasm within 0.50-0.75m (plus +-0.18m shoulders) even if `v_cmd + tv` curves past it!
                    int lmCmd, omCmd;
                    StateExtractor.GetPhysicsMasks(out lmCmd, out omCmd);
                    float baseYC = pPos.y;
                    float fyC;
                    if (StateExtractor.TryGetFloorY(pPos, pPos.y, lmCmd, out fyC)) baseYC = fyC;
                    float cmdMax = (tv.sqrMagnitude > 1.0f) ? 0.80f : 0.60f;
                    float cmdWall = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseYC, pPos.z), cmdDir, cmdMax, baseYC, omCmd);
                    if (0.50f <= cmdWall && IsOpenChasmPoint(new Vector3(pPos.x + cmdDir.x * 0.50f, baseYC, pPos.z + cmdDir.z * 0.50f), baseYC, lmCmd, omCmd))
                        return false;
                    if (tv.sqrMagnitude > 1.0f)
                    {
                        Vector3 cmdPerp = new Vector3(-cmdDir.z, 0f, cmdDir.x);
                        if (0.55f <= cmdWall && (
                            IsOpenChasmPoint(new Vector3(pPos.x + cmdDir.x * 0.55f + cmdPerp.x * 0.18f, baseYC, pPos.z + cmdDir.z * 0.55f + cmdPerp.z * 0.18f), baseYC, lmCmd, omCmd) ||
                            IsOpenChasmPoint(new Vector3(pPos.x + cmdDir.x * 0.55f - cmdPerp.x * 0.18f, baseYC, pPos.z + cmdDir.z * 0.55f - cmdPerp.z * 0.18f), baseYC, lmCmd, omCmd)))
                            return false;
                        if (0.75f <= cmdWall && IsOpenChasmPoint(new Vector3(pPos.x + cmdDir.x * 0.75f, baseYC, pPos.z + cmdDir.z * 0.75f), baseYC, lmCmd, omCmd))
                            return false;
                    }
                }
                float rx = cmdDir.x * effSpd + tv.x;
                float rz = cmdDir.z * effSpd + tv.y;
                float rm = Mathf.Sqrt(rx * rx + rz * rz);
                if (rm > 0.35f)
                {
                    Vector3 resDir = new Vector3(rx / rm, 0f, rz / rm);
                    // On fast travelators (|tv| > 1 m/s), never shorten forward cliff lookahead to 0.52m tightCreep:
                    // inner 90-deg chasm corners sit ~0.85m diagonally ahead and catch chefs whose resultant velocity
                    // aims across the corner!
                    bool useTight = tightCreep && (tv.sqrMagnitude <= 1.0f) && (rm <= 2.45f);
                    bool needFast = (fastNav && !useTight) || rm > 2.65f;
                    if (!IsSafeStepDirection(pPos, resDir, needFast, pgo, useTight)) return false;
                    if (rm > 3.8f)
                    {
                        int lm, om;
                        StateExtractor.GetPhysicsMasks(out lm, out om);
                        float baseY = pPos.y;
                        float f0;
                        if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out f0)) baseY = f0;
                        float maxR = (rm > 7.0f) ? 2.45f : 2.00f;
                        float wallR = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), resDir, maxR, baseY, om);
                        if (1.85f <= wallR && IsOpenChasmPoint(new Vector3(pPos.x + resDir.x * 1.85f, baseY, pPos.z + resDir.z * 1.85f), baseY, lm, om))
                            return false;
                        if (rm > 7.0f && 2.35f <= wallR && IsOpenChasmPoint(new Vector3(pPos.x + resDir.x * 2.35f, baseY, pPos.z + resDir.z * 2.35f), baseY, lm, om))
                            return false;
                    }
                    // Pure-physics post-seam belt-transition guard: `tv` is a spatially piecewise-constant field!
                    // Counter-steering hard against `tv_1` (e.g. +5 m/s E on a <-5 belt) looks safe on `tv_1`,
                    // but the instant the chef crosses a seam onto `tv_2` (90-deg bend or solid floor `qTv=0`),
                    // true world velocity instantaneously jumps to `v_next = v_cmd + qTv` (up to 9.7 m/s into an inner chasm!).
                    if (effSpd > 0.05f && tv.sqrMagnitude > 1.0f)
                    {
                        int lmS, omS;
                        StateExtractor.GetPhysicsMasks(out lmS, out omS);
                        float baseYS = pPos.y;
                        float f0S;
                        if (StateExtractor.TryGetFloorY(pPos, pPos.y, lmS, out f0S)) baseYS = f0S;
                        float maxSeam = (rm > 2.45f) ? 0.95f : 0.55f;
                        float wallSeam = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseYS, pPos.z), resDir, maxSeam, baseYS, omS);
                        for (int si = 0; si < 2; si++)
                        {
                            float sd = (si == 0) ? 0.50f : 0.90f;
                            if (sd > maxSeam || sd > wallSeam) break;
                            Vector3 qPt = new Vector3(pPos.x + resDir.x * sd, baseYS, pPos.z + resDir.z * sd);
                            float qFy; Vector2 qTv;
                            byte qFl = StateExtractor.ProbeCellFast(qPt, baseYS, lmS, omS, out qFy, out qTv);
                            if ((qFl & 16) == 0) qTv = Vector2.zero;
                            if ((qTv - tv).sqrMagnitude > 2.25f)
                            {
                                float nx = cmdDir.x * effSpd + qTv.x;
                                float nz = cmdDir.z * effSpd + qTv.y;
                                float nm = Mathf.Sqrt(nx * nx + nz * nz);
                                if (nm > 0.35f)
                                {
                                    Vector3 nDir = new Vector3(nx / nm, 0f, nz / nm);
                                    Vector3 nPerp = new Vector3(-nDir.z, 0f, nDir.x);
                                    float nMax = (nm > 6.5f) ? 1.45f : 0.95f;
                                    float nWall = StateExtractor.DistanceToSolidBarrier(new Vector3(qPt.x, qFy, qPt.z), nDir, nMax, qFy, omS);
                                    if (0.45f <= nWall && IsOpenChasmPoint(new Vector3(qPt.x + nDir.x * 0.45f, qFy, qPt.z + nDir.z * 0.45f), qFy, lmS, omS))
                                        return false;
                                    if (0.60f <= nWall)
                                    {
                                        Vector3 q60 = new Vector3(qPt.x + nDir.x * 0.60f, qFy, qPt.z + nDir.z * 0.60f);
                                        if (IsOpenChasmPoint(new Vector3(q60.x + nPerp.x * 0.18f, qFy, q60.z + nPerp.z * 0.18f), qFy, lmS, omS) ||
                                            IsOpenChasmPoint(new Vector3(q60.x - nPerp.x * 0.18f, qFy, q60.z - nPerp.z * 0.18f), qFy, lmS, omS))
                                            return false;
                                    }
                                    if (0.85f <= nWall && IsOpenChasmPoint(new Vector3(qPt.x + nDir.x * 0.85f, qFy, qPt.z + nDir.z * 0.85f), qFy, lmS, omS))
                                        return false;
                                    if (nm > 6.5f && 1.35f <= nWall && IsOpenChasmPoint(new Vector3(qPt.x + nDir.x * 1.35f, qFy, qPt.z + nDir.z * 1.35f), qFy, lmS, omS))
                                        return false;
                                }
                                break;
                            }
                        }
                    }
                }
                return true;
            }
            if (effSpd <= 0.05f) return true;
            return IsSafeStepDirection(pPos, cmdDir, fastNav, pgo, false);
        }

        private static bool TryEscapeSinkingFloor(int idx, Vector3 pPos, int lm, int om)
        {
            for (int pass = 0; pass < 2; pass++)
            {
                bool checkShoulders = (pass == 0);
                Vector3 bestEsc = Vector3.zero;
                float bestDist = 1e9f;
                for (int i = 0; i < 16; i++)
                {
                    float ang = i * 22.5f * Mathf.Deg2Rad;
                    Vector3 escDir = new Vector3(Mathf.Sin(ang), 0f, Mathf.Cos(ang));
                    float dSolid;
                    if (TryFindSolidEscapeDist(pPos, escDir, lm, om, out dSolid, checkShoulders) && dSolid < bestDist)
                    {
                        bestDist = dSolid;
                        bestEsc = escDir;
                    }
                }
                if (bestDist < 1e8f)
                {
                    InputInjector.ApplyWorldMove(idx, bestEsc.x, bestEsc.z, false, false, false);
                    return true;
                }
            }
            return false;
        }

        private static bool TryFindSolidEscapeDist(Vector3 pPos, Vector3 dir, int lm, int om, out float distOut, bool checkShoulders = true)
        {
            distOut = 1e9f;
            if (dir.x * dir.x + dir.z * dir.z < 1e-4f) return false;
            float fy;
            // Scan up to 6.40m in fine 0.40m steps across a CONNECTED sinking stepping-stone / bridge to find the
            // nearest non-sinking solid island edge. Pass `pPos.y` (NOT `pPos.y + 0.75f`!) as `refY` because
            // `HasExactFloorPointWithCol` already casts down from `refY + 1.05f` with a +-0.90m acceptance window;
            // passing elevated `refY` blinded downward escape onto stairs/landings! Never allow full-step void gaps
            // (`>=0.40m`) so chefs never swerve off the side of a narrow sinking rock finger into acid!
            Vector3 perp = new Vector3(-dir.z, 0f, dir.x);
            for (int step = 1; step <= 16; step++)
            {
                float d = step * 0.40f;
                Vector3 pt = new Vector3(pPos.x + dir.x * d, pPos.y, pPos.z + dir.z * d);
                if (StateExtractor.TryGetFloorY(pt, pPos.y, lm, out fy) &&
                    fy >= pPos.y - 0.55f &&
                    !StateExtractor.HasSolidObstacleAtPublic(pt, fy, om) &&
                    !IsOpenChasmPoint(new Vector3(pt.x, fy, pt.z), fy, lm, om))
                {
                    distOut = d;
                    return true;
                }
                bool hasCont = StateExtractor.HasAnyFloorIncludingSinking(pt, pPos.y, lm);
                if (!hasCont && step > 1)
                {
                    // Allow at most a narrow <=0.36m docking seam (both sides bridged within +-0.18m).
                    Vector3 pPrev = new Vector3(pPos.x + dir.x * (d - 0.18f), pPos.y, pPos.z + dir.z * (d - 0.18f));
                    Vector3 pNext = new Vector3(pPos.x + dir.x * (d + 0.18f), pPos.y, pPos.z + dir.z * (d + 0.18f));
                    hasCont = StateExtractor.HasAnyFloorIncludingSinking(pPrev, pPos.y, lm) &&
                              StateExtractor.HasAnyFloorIncludingSinking(pNext, pPos.y, lm);
                }
                if (!hasCont) break;
                if (checkShoulders && step == 1)
                {
                    // Verify +-0.18m shoulders at 0.40m so escape stays squarely on a narrow sinking rock bridge!
                    Vector3 pL = new Vector3(pt.x + perp.x * 0.18f, pPos.y, pt.z + perp.z * 0.18f);
                    Vector3 pR = new Vector3(pt.x - perp.x * 0.18f, pPos.y, pt.z - perp.z * 0.18f);
                    if (!StateExtractor.HasAnyFloorIncludingSinking(pL, pPos.y, lm) ||
                        !StateExtractor.HasAnyFloorIncludingSinking(pR, pPos.y, lm))
                    {
                        break;
                    }
                }
            }
            return false;
        }

        private static bool IsSafeEscapeFromSinking(Vector3 pPos, Vector3 dir, int lm, int om)
        {
            float dummy;
            if (TryFindSolidEscapeDist(pPos, dir, lm, om, out dummy, true)) return true;
            return TryFindSolidEscapeDist(pPos, dir, lm, om, out dummy, false);
        }

        internal static bool IsSafeEscapeFromSinkingPublic(Vector3 pPos, Vector3 dir, int lm, int om)
        {
            return IsSafeEscapeFromSinking(pPos, dir, lm, om);
        }

    }
}
