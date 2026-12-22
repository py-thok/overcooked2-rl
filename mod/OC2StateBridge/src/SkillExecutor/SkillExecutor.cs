using System;
using System.Collections.Generic;
using System.Text;
using BepInEx.Logging;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Pure-Geometry 25Hz Dynamic Skill Executor core: opcodes, ChefTask state, lifecycle (Cancel, StartSkillStep, InitTask, Tick with SettleFrames grace), ClientTime sync, pickup cooldown, and 3D/piloting ComputeChanged.
    /// </summary>
    public static partial class SkillExecutor
    {
        public const int OP_WAIT = 0;
        public const int OP_INTERACT = 1;
        public const int OP_WORK = 2;
        public const int OP_THROW_AT = 3;
        public const int OP_RAW_MOVE = 4;

        private class ChefTask
        {
            public int Op;
            public int TargetId;
            public float RawDx;
            public float RawDz;
            public GameObject TargetObj;

            public int Phase;          // 0=nav, 1=fired/settle, 2=throw_aim, 3=done
            public int SettleFrames;
            public float Elapsed;
            public float StallTimer;
            public Vector3 StallRefPos;
            public Vector3 StartPos;
            public Vector3 PrevPos;
            public Vector3 WorldVelXZ;

            public int InitHeldId;
            public float InitWorkProg;
            public int InitSinkDirty;
            public bool InitFireLit;
            public bool EverWorked;
            public bool EarlyStopTrigger;
            public bool PathReachedGoal;
            public bool AimingThrow;
            public string Status;      // "moving", "working", "done", "stalled", "invalid"

            // Piloting tracking (MovingPlatform2-5)
            public bool IsPilotingTask;
            public GameObject PilotedPlatObj;
            public Vector3 InitPlatPos;
            public float InitPlatRotY;
            public Vector3 PlatStallRefPos;
            public float PlatStallRefRotY;

            // Local dynamic A* cached path
            public Vector3[] Waypoints = new Vector3[32];
            public int WaypointCount;
            public int WaypointIdx;
            public float NextPlanTime;
        }

        private static readonly ChefTask[] _tasks = new ChefTask[2] { new ChefTask(), new ChefTask() };
        private static readonly int[] _activeLiftTid = new int[2] { 0, 0 };
        private static readonly float[] _activeLiftOriginY = new float[2] { 0f, 0f };
        private static readonly bool[] _wasTeleporting = new bool[2] { false, false };
        private static readonly Vector3[] _teleportStartPos = new Vector3[2];
        private static bool _active = false;
        private static float _maxDt = 1.0f;
        private static float _elapsed = 0f;
        private static float _wallStart = 0f;
        private static int _frames = 0;
        private static Action<string> _callback = null;
        private static StateServer.SyncRequest _syncReq = null;
        private static StateServer _syncServer = null;
        private static readonly StringBuilder _metaSb = new StringBuilder(256);


        private static readonly System.Reflection.FieldInfo _fLastPickupTs =
            typeof(ClientPlayerControlsImpl_Default).GetField(
                "m_lastPickupTimestamp",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);

        private static readonly System.Reflection.FieldInfo _fClientLocalTime =
            typeof(ClientTime).GetField(
                "m_fLocalRunningTime",
                System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);

        private static void SyncClientTimeToGameDt(float dt)
        {
            if (_fClientLocalTime == null || Time.captureFramerate <= 0 || dt <= 0f) return;
            try
            {
                float wallDelta = ClientTime.DeltaTime();
                float deficit = dt - wallDelta;
                if (deficit > 0.0005f)
                {
                    object curObj = _fClientLocalTime.GetValue(null);
                    if (curObj is float)
                    {
                        _fClientLocalTime.SetValue(null, (float)curObj + deficit);
                    }
                }
            }
            catch { }
        }

        private static bool IsPickupOnCooldown(GameObject pgo)
        {
            if (pgo == null || _fLastPickupTs == null) return false;
            try
            {
                ClientPlayerControlsImpl_Default impl = pgo.GetComponent<ClientPlayerControlsImpl_Default>();
                if (impl == null) return false;
                object v = _fLastPickupTs.GetValue(impl);
                if (v is float)
                {
                    return ClientTime.Time() < (float)v;
                }
            }
            catch { }
            return false;
        }

        public static bool IsActive { get { return _active; } }

        public static void Cancel()
        {
            _active = false;
            _callback = null;
            _syncReq = null;
            _syncServer = null;
            _activeLiftTid[0] = 0;
            _activeLiftTid[1] = 0;
            _activeLiftOriginY[0] = 0f;
            _activeLiftOriginY[1] = 0f;
            _wasTeleporting[0] = false;
            _wasTeleporting[1] = false;
            InputInjector.ZeroAllInputs();
        }

        public static void StartSkillStep(
            int op0, int tid0, float dx0, float dz0,
            int op1, int tid1, float dx1, float dz1,
            float maxDt,
            Action<string> onComplete,
            ManualLogSource log)
        {
            StartSkillStepInternal(op0, tid0, dx0, dz0, op1, tid1, dx1, dz1, maxDt, onComplete, null, null, log);
        }

        public static void StartSkillStepBuilder(
            int op0, int tid0, float dx0, float dz0,
            int op1, int tid1, float dx1, float dz1,
            float maxDt,
            StateServer.SyncRequest req,
            StateServer server,
            ManualLogSource log)
        {
            StartSkillStepInternal(op0, tid0, dx0, dz0, op1, tid1, dx1, dz1, maxDt, null, req, server, log);
        }

        private static void StartSkillStepInternal(
            int op0, int tid0, float dx0, float dz0,
            int op1, int tid1, float dx1, float dz1,
            float maxDt,
            Action<string> onComplete,
            StateServer.SyncRequest syncReq,
            StateServer syncServer,
            ManualLogSource log)
        {
            InputInjector.EnsureHooked(log, false);
            GameObject[] players = StateExtractor.GetPlayersCached(false);
            if (players == null || players.Length < 2)
                players = StateExtractor.GetPlayersCached(true);

            _active = true;
            _maxDt = Mathf.Clamp(maxDt, 0.12f, 2.0f);
            _elapsed = 0f;
            _frames = 0;
            _wallStart = Time.realtimeSinceStartup;
            _callback = onComplete;
            _syncReq = syncReq;
            _syncServer = syncServer;

            InitTask(0, op0, tid0, dx0, dz0, players);
            InitTask(1, op1, tid1, dx1, dz1, players);

            // If both are WAIT, run a short 0.24s tick so game timers/pots progress smoothly
            if (op0 == OP_WAIT && op1 == OP_WAIT) _maxDt = Mathf.Min(_maxDt, 0.24f);
            // If either is RAW_MOVE and the other is WAIT/RAW_MOVE:
            //   - Walking RAW_MOVE stays capped at 0.40s for crisp steering
            //   - Piloting RAW_MOVE gets 0.85s (2-3 grid cells per macro-step, with 0.24s rail-stop early-stop!)
            if ((op0 == OP_RAW_MOVE || op0 == OP_WAIT) && (op1 == OP_RAW_MOVE || op1 == OP_WAIT))
            {
                bool anyPiloting = _tasks[0].IsPilotingTask || _tasks[1].IsPilotingTask;
                _maxDt = Mathf.Min(_maxDt, anyPiloting ? 0.85f : 0.40f);
            }

            EnvControl.SetPausedSilent(false);
            if (EnvControl.IsHeadless) Time.captureFramerate = 25;
            EnvControl.ApplyTimeScale();

            // Apply initial frame controls immediately so frame 0 starts moving/acting with zero dead frame
            StepChef(0, players, 0f);
            StepChef(1, players, 0f);
        }

        private static void InitTask(int idx, int op, int tid, float dx, float dz, GameObject[] players)
        {
            ChefTask t = _tasks[idx];
            bool continuing = (op == t.Op && tid == t.TargetId &&
                               op != OP_WAIT && op != OP_RAW_MOVE && tid != 0 &&
                               (t.Status == "moving" || t.Status == "working"));
            float prevElapsed = t.Elapsed;
            GameObject pgo = (players != null && idx < players.Length) ? players[idx] : null;
            Vector3 curPos = pgo != null ? pgo.transform.position : Vector3.zero;

            t.Op = op;
            t.TargetId = tid;
            t.RawDx = dx;
            t.RawDz = dz;
            t.TargetObj = (tid != 0) ? StateExtractor.TryGetObjectById(tid) : null;
            t.Phase = 0;
            t.SettleFrames = 0;
            t.AimingThrow = false;
            t.Elapsed = 0f;
            t.EarlyStopTrigger = false;
            t.Status = (op == OP_WAIT) ? "done" : "moving";
            if (!continuing)
            {
                t.StallTimer = 0f;
                t.StallRefPos = curPos;
                t.EverWorked = false;
                t.PathReachedGoal = false;
                t.WaypointCount = 0;
                t.WaypointIdx = 0;
                t.NextPlanTime = 0f;
            }
            else
            {
                if (op != OP_WORK) t.EverWorked = false;
                Vector3 sd = curPos - t.StallRefPos;
                sd.y = 0f;
                if (sd.magnitude >= 0.14f)
                {
                    t.StallRefPos = curPos;
                    t.StallTimer = 0f;
                }
                t.NextPlanTime = t.WaypointCount > 0 ? Mathf.Max(0f, t.NextPlanTime - prevElapsed) : 0f;
            }

            t.StartPos = curPos;
            if (op == OP_INTERACT && StateExtractor.IsLiftId(tid))
            {
                if (_activeLiftTid[idx] != tid)
                {
                    _activeLiftTid[idx] = tid;
                    _activeLiftOriginY[idx] = t.StartPos.y;
                }
            }
            else
            {
                _activeLiftTid[idx] = 0;
            }
            t.PrevPos = t.StartPos;
            t.WorldVelXZ = Vector3.zero;
            t.InitHeldId = GetHeldId(pgo);
            t.InitWorkProg = ReadTargetWorkProgress(t.TargetObj);
            t.InitSinkDirty = ReadTargetSinkDirty(t.TargetObj);
            t.InitFireLit = ReadTargetFireLit(t.TargetObj);

            t.IsPilotingTask = false;
            t.PilotedPlatObj = null;
            t.InitPlatPos = Vector3.zero;
            t.InitPlatRotY = 0f;
            t.PlatStallRefPos = Vector3.zero;
            t.PlatStallRefRotY = 0f;
            if (op == OP_RAW_MOVE && pgo != null)
            {
                PlayerControls pcInit = pgo.GetComponent<PlayerControls>();
                if (pcInit != null && !pcInit.enabled && !StateExtractor.IsChefTeleporting(pgo) && !StateExtractor.IsChefIncapacitated(pgo))
                {
                    t.IsPilotingTask = true;
                    StateExtractor.TryGetNearestPilotedPlatform(t.StartPos, out t.PilotedPlatObj, out t.InitPlatPos, out t.InitPlatRotY);
                    t.PlatStallRefPos = t.InitPlatPos;
                    t.PlatStallRefRotY = t.InitPlatRotY;
                }
            }

            if ((op == OP_INTERACT || op == OP_WORK || op == OP_THROW_AT) && (t.TargetObj == null || !t.TargetObj.activeInHierarchy))
            {
                // Mid-WORK item destruction means chopping finished between snapshot and next macro step.
                t.Status = (op == OP_WORK && t.EverWorked) ? "done" : "invalid";
                t.Phase = 3;
                t.EarlyStopTrigger = true;
            }
            if (op == OP_THROW_AT && pgo != null && !StateExtractor.CanObjectBeThrown(GetHeldObj(pgo)))
            {
                t.Status = "invalid";
                t.Phase = 3;
                t.EarlyStopTrigger = true;
            }
            // A falling / respawning chef is a passive WAIT: it must never cut the teammate's macro step short.
            if (StateExtractor.IsChefIncapacitated(pgo))
            {
                t.Status = "falling";
                t.Phase = 3;
                t.EarlyStopTrigger = false;
            }
        }

        public static void Tick(ManualLogSource log)
        {
            if (!_active) return;

            float dt = Time.deltaTime;
            SyncClientTimeToGameDt(dt);
            _frames++;
            _elapsed += dt;

            ServerKitchenFlowControllerBase flow;
            bool roundActive = EnvControl.IsRoundActive(out flow);
            bool wallTimeout = (Time.realtimeSinceStartup - _wallStart) > 6.0f;

            GameObject[] players = StateExtractor.GetPlayersCached(false);
            bool anySettling = (_tasks[0].Phase == 1 || _tasks[0].Phase == 2 || _tasks[0].AimingThrow ||
                                _tasks[1].Phase == 1 || _tasks[1].Phase == 2 || _tasks[1].AimingThrow);
            float effectiveMaxDt = anySettling ? (_maxDt + 0.35f) : _maxDt;
            if (roundActive && !wallTimeout && _elapsed < effectiveMaxDt - 0.005f)
            {
                // Refresh sinking-floor / vertical-lift bounds every tick (~0.01ms, zero-GC) so retracting
                // bridges (e.g. s_space_6_2) are detected on frame 1 instead of waiting up to 1.8s!
                StateExtractor.UpdateAutomaticLiftTracking();
                StepChef(0, players, dt);
                StepChef(1, players, dt);
            }

            // Never truncate a just-fired PICKUP/USE/THROW mid-settle (Phase 1 or 2) due to `_maxDt` or the
            // teammate's EarlyStopTrigger: finishing the 2 settle micro-frames (~0.08s) guarantees `status="done"`
            // and eliminates commitment-driven interaction undo (e.g. placing a bowl into an Oven then immediately removing it).
            anySettling = (_tasks[0].Phase == 1 || _tasks[0].Phase == 2 || _tasks[0].AimingThrow ||
                           _tasks[1].Phase == 1 || _tasks[1].Phase == 2 || _tasks[1].AimingThrow);
            effectiveMaxDt = anySettling ? (_maxDt + 0.35f) : _maxDt;
            bool triggerStop = !roundActive || wallTimeout || (_elapsed >= effectiveMaxDt - 0.005f)
                               || (!anySettling && (_tasks[0].EarlyStopTrigger || _tasks[1].EarlyStopTrigger));
            if (!triggerStop) return;

            // Finalize macro step!
            _active = false;
            for (int i = 0; i < 2; i++)
            {
                ChefTask ti = _tasks[i];
                if (ti.Op == OP_WORK && ti.EverWorked && ti.Status == "working" &&
                    (ti.TargetObj == null || !ti.TargetObj.activeInHierarchy))
                {
                    ti.Status = "done";
                    ti.Phase = 3;
                }
                else if (ti.Op == OP_RAW_MOVE && ti.Status == "moving")
                {
                    ti.Status = "done";
                    ti.Phase = 3;
                }
            }
            InputInjector.ReleaseEdgeButtons();
            // Keep USE held ONLY if a chef is mid-WORK (still chopping/washing/spraying) so next step continues seamlessly
            for (int i = 0; i < 2; i++)
            {
                if (!(_tasks[i].Op == OP_WORK && _tasks[i].Status == "working"))
                {
                    InputInjector.ApplyWorldMove(i, 0f, 0f, false, false, false);
                }
            }
            EnvControl.SetPausedSilent(true);

            EnvControl.LastStepFrames = _frames;
            EnvControl.LastStepDt = _elapsed;

            // Build skill_meta JSON (including per-chef physical change detection for RL^2!)
            _metaSb.Length = 0;
            JsonWriter mw = new JsonWriter(_metaSb);
            mw.BeginObject();
            mw.Key("ticks"); mw.Value(_frames);
            mw.Key("dt"); mw.Value(Mathf.Round(_elapsed * 1000f) / 1000f);
            mw.Key("chefs");
            mw.BeginArray();
            for (int i = 0; i < 2; i++)
            {
                ChefTask t = _tasks[i];
                GameObject pgo = (players != null && i < players.Length) ? players[i] : null;
                bool changed = ComputeChanged(t, pgo);
                mw.BeginObject();
                mw.Key("status"); mw.Value(t.Status);
                mw.Key("changed"); mw.Value(changed);
                mw.EndObject();
            }
            mw.EndArray();
            mw.EndObject();

            Action<string> cb = _callback;
            StateServer.SyncRequest sreq = _syncReq;
            StateServer ssrv = _syncServer;
            _callback = null;
            _syncReq = null;
            _syncServer = null;
            if (sreq != null && ssrv != null)
            {
                StringBuilder sb = StateExtractor.CollectStepV4Builder(_metaSb);
                EnvControl.LastStepMs = (Time.realtimeSinceStartup - _wallStart) * 1000f;
                ssrv.CompleteStateFromBuilder(sreq, sb);
            }
            else if (cb != null)
            {
                string json = StateExtractor.CollectStepV4(_metaSb.ToString());
                EnvControl.LastStepMs = (Time.realtimeSinceStartup - _wallStart) * 1000f;
                cb(json);
            }
            if (wallTimeout && log != null)
                log.LogWarning("[OC2Bridge v4] STEP_SKILL_2P hit 6s wall-clock safety timeout");
        }

        private static bool HasPilotedPlatformMoved(ChefTask t, float minDisp, float minDeg)
        {
            if (t.PilotedPlatObj == null) return false;
            Vector3 dp = t.PilotedPlatObj.transform.position - t.InitPlatPos;
            if (dp.magnitude >= minDisp) return true;
            float dAng = Mathf.Abs(Mathf.DeltaAngle(t.PilotedPlatObj.transform.eulerAngles.y, t.InitPlatRotY));
            return dAng >= minDeg;
        }

        private static bool ComputeChanged(ChefTask t, GameObject pgo)
        {
            if (t.Op == OP_WAIT) return true;
            if (t.Status == "invalid" || t.Status == "stalled" || t.Status == "falling") return false;
            if (pgo == null) return false;
            if (t.IsPilotingTask && t.PilotedPlatObj != null)
            {
                return HasPilotedPlatformMoved(t, 0.12f, 2.5f);
            }
            int nowHeld = GetHeldId(pgo);
            if (nowHeld != t.InitHeldId) return true;
            if (t.Op == OP_WORK)
            {
                if (t.Status == "done") return true;
                float nowWp = ReadTargetWorkProgress(t.TargetObj);
                if (nowWp > t.InitWorkProg + 0.01f) return true;
                if (ReadTargetSinkDirty(t.TargetObj) < t.InitSinkDirty) return true;
                if (t.InitFireLit && !ReadTargetFireLit(t.TargetObj)) return true;
                if (t.EverWorked) return true;
            }
            // Measure full 3D displacement so vertical lift rides (s_city_h3) report changed=true!
            Vector3 d = pgo.transform.position - t.StartPos;
            if (d.magnitude > 0.20f) return true;
            return t.Status == "done";
        }

    }
}
