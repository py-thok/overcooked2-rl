using System;
using System.Reflection;
using BepInEx.Logging;
using Team17.Online;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Environment control for RL training (v4: 2P Co-op, Instant Intro Skip, 25Hz Skill Lockstep).
    /// All methods must be called on the Unity main thread.
    /// </summary>
    public static class EnvControl
    {
        private static MethodInfo _serverLoadLevel;
        private static MethodInfo _serverSetupCoop;
        private static MethodInfo _serverUsersChanged;
        private static FieldInfo _fTutorialDismissed;
        private static FieldInfo _fTutorialController;
        private static FieldInfo _fTimeManagerInst;
        private static FieldInfo _fDebugTimeScale;
        private static object _lastSyncedTm;
        private static float _lastSyncedDebugScale = -999f;

        private static bool _autoSkipIntro = false;
        private static string _introTargetScene = null;
        private static bool _introSawUnload = false;
        private static float _lastIntroLogTime = -10f;
        private static float _nextPopupScanTime = 0f;

        public static bool AutoSkipIntro { get { return _autoSkipIntro; } }

        private static void EnsureReflection()
        {
            if (_serverLoadLevel != null && _fTimeManagerInst != null) return;
            BindingFlags sbf = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
            BindingFlags ibf = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
            if (_serverLoadLevel == null)
            {
                Type t = typeof(GameUtils).Assembly.GetType("ServerMessenger");
                if (t != null)
                {
                    _serverLoadLevel = t.GetMethod("LoadLevel", sbf, null,
                        new Type[] { typeof(string), typeof(GameState), typeof(bool), typeof(GameState) }, null);
                    _serverSetupCoop = t.GetMethod("SetupCoopSession", sbf);
                    _serverUsersChanged = t.GetMethod("UsersChanged", sbf, null, Type.EmptyTypes, null);
                }
                _fTutorialDismissed = typeof(ClientTutorialPopupController).GetField("m_dismissed", ibf);
                _fTutorialController = typeof(ClientTutorialPopupController).GetField("m_controller", ibf);
            }
            if (_fTimeManagerInst == null)
            {
                _fTimeManagerInst = typeof(TimeManager).GetField("s_timeManager", sbf);
                _fDebugTimeScale = typeof(TimeManager).GetField("m_debugtimeScale", ibf);
            }
        }

        /// <summary>
        /// Sets BOTH Unity Time.timeScale AND Overcooked! 2's TimeManager.m_debugtimeScale (zero-alloc when unchanged).
        /// TimeManager.Update() overwrites Time.timeScale = m_debugtimeScale every frame; syncing both prevents
        /// 1.0x real-time 2000-FPS busy-spins during screen transitions and Ready/Go intro countdowns!
        /// </summary>
        private static void SetTimeScaleBoth(float scale)
        {
            Time.timeScale = scale;
            try
            {
                if (_fTimeManagerInst == null || _fDebugTimeScale == null) EnsureReflection();
                if (_fTimeManagerInst != null && _fDebugTimeScale != null)
                {
                    object tm = _fTimeManagerInst.GetValue(null);
                    if (tm != null && (!object.ReferenceEquals(tm, _lastSyncedTm) || scale != _lastSyncedDebugScale))
                    {
                        _fDebugTimeScale.SetValue(tm, scale);
                        _lastSyncedTm = tm;
                        _lastSyncedDebugScale = scale;
                    }
                }
            }
            catch { }
        }

        /// <summary>True while Unity/LoadingScreenFlow is transitioning or activating a scene (unsafe for native scene scans).</summary>
        public static bool IsSceneLoading()
        {
            try
            {
                if (LoadingScreenFlow.IsLoading) return true;
            }
            catch { }
            string curScene = SceneManager.GetActiveScene().name;
            return string.IsNullOrEmpty(curScene) || curScene == "Loading"
                || curScene == "Boot" || curScene == "Ident" || curScene == "StartScreen";
        }

        /// <summary>True when purely waiting on Unity's background LoadLevelAsync thread with no active screen fade.</summary>
        public static bool IsWaitingAsyncLoad()
        {
            try
            {
                if (!LoadingScreenFlow.IsLoading) return false;
                if (SceneManager.GetActiveScene().name != "Loading") return false;
                ScreenTransitionManager stm = GameUtils.RequireManager<ScreenTransitionManager>();
                return (stm == null || stm.IsIdle);
            }
            catch { return false; }
        }

        private static void InvokeServerLoadLevel(string sceneName)
        {
            EnsureReflection();
            MultiplayerController mc = GameUtils.RequireManager<MultiplayerController>();
            if (mc != null) mc.StopSynchronisation();
            _serverLoadLevel.Invoke(null, new object[] { sceneName, GameState.LoadKitchen, true, GameState.RunKitchen });
        }

        /// <summary>Current user count in ServerUserSystem (2 == true 2P Co-op with 1x chop multiplier).</summary>
        public static int GetUserCount()
        {
            try
            {
                return ServerUserSystem.m_Users != null ? ServerUserSystem.m_Users.Count : 0;
            }
            catch { return 0; }
        }

        /// <summary>True ONLY when round has actually started (past tutorial popup & Ready/Go countdown, gameplay unpaused).</summary>
        public static bool IsRoundActive(out ServerKitchenFlowControllerBase flow)
        {
            flow = null;
            try
            {
                if (IsSceneLoading())
                {
                    return false;
                }
                IFlowController f = GameUtils.GetFlowController();
                flow = f as ServerKitchenFlowControllerBase;
                if (flow == null) return false;
                if (!flow.InRound) return false;
                if (TimeManager.IsPaused(TimeManager.PauseLayer.Main)) return false;
                return true;
            }
            catch
            {
                return false;
            }
        }

        /// <summary>
        /// Ensure a true 2-Player Local Co-op session (ServerUserSystem.m_Users.Count == 2).
        /// Eliminates the 5x SingleplayerChopTimeMultiplier (35 chops = 7.0s -> 7 chops = 1.4s)
        /// and assigns Chef 0 -> User 0, Chef 1 -> User 1 natively without PlayerSwitchingManager hacks.
        /// </summary>
        public static bool EnsureTwoPlayerCoop(ManualLogSource log)
        {
            try
            {
                EnsureReflection();
                int before = GetUserCount();
                if (before >= 2) return true;

                // If user 0 isn't registered yet, try ResetUsersToOffline or wait until engagement completes.
                if (before == 0)
                {
                    PlayerManager pm = GameUtils.RequireManager<PlayerManager>();
                    if (pm != null && pm.HasPlayer())
                    {
                        ServerUserSystem.AddUser(
                            true,
                            ServerUserSystem.s_LocalMachineId,
                            null, 0u, 0u,
                            EngagementSlot.One,
                            PadSide.Both,
                            TeamID.None,
                            User.PartyPersistance.Remain);
                    }
                }

                if (GetUserCount() == 1)
                {
                    bool ok = ServerUserSystem.SplitUser(EngagementSlot.One);
                    if (!ok)
                    {
                        // Fallback: add 2nd local split guest user directly
                        ServerUserSystem.AddUser(
                            true,
                            ServerUserSystem.s_LocalMachineId,
                            null, 0u, 0u,
                            EngagementSlot.One,
                            PadSide.Right,
                            TeamID.None,
                            User.PartyPersistance.Remain,
                            null, 127u, null,
                            User.SplitStatus.SplitPadGuest);
                    }
                }

                int after = GetUserCount();
                if (after >= 2)
                {
                    if (_serverUsersChanged != null)
                    {
                        try { _serverUsersChanged.Invoke(null, null); } catch { }
                    }
                    try { UserSystemUtils.BuildGameInputConfig(); } catch { }
                    if (log != null) log.LogInfo("[OC2Bridge] 2P Co-op enabled: users=" + after + " (client=" + ClientUserSystem.m_Users.Count + ")");
                    return true;
                }
                return false;
            }
            catch (Exception e)
            {
                if (log != null) log.LogWarning("[OC2Bridge] EnsureTwoPlayerCoop failed: " + e.Message);
                return false;
            }
        }

        /// <summary>
        /// Overcooked! 2 freezes the round timer (and therefore ALL order expiration) until the
        /// first delivery whenever m_recipesBeforeTimerStarts > 0 (ServerCampaignMode.Begin
        /// registers a Suppressor on the ServerRoundTimer). Under RL exploration this is a
        /// degenerate incentive: never delivering yields exactly 0 while delivering once activates
        /// -30/order timeouts, so the optimal policy is "never cook" and every episode burns the
        /// artificial max_steps cap. We release the suppressor at round start so the timer and
        /// order expiry run natively from t=0; episodes then end at the level's real time_limit.
        /// </summary>
        public static void SkipFirstOrderTimerFreeze(ServerKitchenFlowControllerBase flow, ManualLogSource log)
        {
            try
            {
                if (flow == null) return;
                IServerRoundTimer roundTimer = flow.RoundTimer;
                if (roundTimer == null || roundTimer.Suppressor == null) return;
                if (!roundTimer.IsSuppressed) return;
                roundTimer.Suppressor.Reset();
                if (log != null) log.LogInfo("[OC2Bridge] recipes_before_timer_starts skipped: round timer + order expiry run from t=0");
            }
            catch (Exception e)
            {
                if (log != null) log.LogWarning("[OC2Bridge] SkipFirstOrderTimerFreeze failed: " + e.Message);
            }
        }

        /// <summary>
        /// Called every Plugin.Update. Automatically dismisses level tutorial popups and
        /// fast-forwards Ready/Go countdowns so round_active starts immediately (~0.2s wall)
        /// with zero 100-step intro freeze.
        /// </summary>
        public static void TickIntroSkip(ManualLogSource log)
        {
            if (!_autoSkipIntro) return;
            try
            {
                string curScene = SceneManager.GetActiveScene().name;
                bool isLoading = false;
                try { isLoading = LoadingScreenFlow.IsLoading; } catch { }

                // While LoadingScreenFlow is active or we haven't entered target scene yet, NEVER query
                // GameUtils.GetFlowController() or FindObjectsOfType (prevents Unity 2017 mid-activation SIGSEGV rc=-11!).
                // Advance ScreenTransitionManager fades at captureFramerate=25, timeScale=6.0 (0.24s/frame -> 1s fade in 5 frames!).
                if (isLoading || curScene == "Loading" || curScene == "Boot" || curScene == "Ident" || curScene == "StartScreen"
                    || (!string.IsNullOrEmpty(_introTargetScene) && curScene != _introTargetScene))
                {
                    if (isLoading || curScene == "Loading" || (!string.IsNullOrEmpty(_introTargetScene) && curScene != _introTargetScene))
                        _introSawUnload = true;
                    _paused = false;
                    _stepping = false;
                    Time.captureFramerate = 25;
                    Time.fixedDeltaTime = 0.02f;
                    SetTimeScaleBoth(6f);
                    return;
                }

                ServerKitchenFlowControllerBase flow;
                bool active = IsRoundActive(out flow);
                if (flow == null)
                {
                    _introSawUnload = true;
                    // Scene activated, waiting for ServerKitchenFlowControllerBase awake/setup
                    Time.captureFramerate = 25;
                    Time.fixedDeltaTime = 0.02f;
                    SetTimeScaleBoth(6f);
                    _paused = false;
                    return;
                }
                if (!_introSawUnload)
                {
                    if (!active)
                    {
                        _introSawUnload = true;
                    }
                    else
                    {
                        // Still on the OLD scene instance right after LoadLevel/RestartLevel was queued!
                        // Advance StartTransitionUp (1.0s) in ~5 frames instead of 1.0x real-time busy-spin.
                        _paused = false;
                        _stepping = false;
                        Time.captureFramerate = 25;
                        Time.fixedDeltaTime = 0.02f;
                        SetTimeScaleBoth(6f);
                        return;
                    }
                }
                if (!active)
                {
                    // Dismiss any active ClientTutorialPopupController (throttled to 4Hz and only once flow exists,
                    // avoiding per-frame FindObjectsOfType during Unity 2017 scene unload/load transitions!).
                    if (Time.realtimeSinceStartup >= _nextPopupScanTime)
                    {
                        _nextPopupScanTime = Time.realtimeSinceStartup + 0.25f;
                        ClientTutorialPopupController[] popups = UnityEngine.Object.FindObjectsOfType<ClientTutorialPopupController>();
                        for (int i = 0; i < popups.Length; i++)
                        {
                            ClientTutorialPopupController pop = popups[i];
                            if (pop == null) continue;
                            if (_fTutorialDismissed != null)
                            {
                                bool already = (bool)_fTutorialDismissed.GetValue(pop);
                                if (!already)
                                {
                                    _fTutorialDismissed.SetValue(pop, true);
                                    if (_fTutorialController != null)
                                    {
                                        TutorialPopupController tc = _fTutorialController.GetValue(pop) as TutorialPopupController;
                                        if (tc != null) tc.OnTutorialDismissed();
                                    }
                                    if (log != null) log.LogInfo("[OC2Bridge] auto-dismissed TutorialPopup!");
                                }
                            }
                        }
                    }

                    // Fast-forward Ready/Go UI timers cleanly (~10 frames total at dt=0.24s/frame)
                    _paused = false;
                    _stepping = false;
                    Time.captureFramerate = 25;
                    Time.fixedDeltaTime = 0.02f;
                    SetTimeScaleBoth(6f);
                    if (log != null && Time.realtimeSinceStartup - _lastIntroLogTime > 3f)
                    {
                        _lastIntroLogTime = Time.realtimeSinceStartup;
                        log.LogInfo("[OC2Bridge] fast-forwarding intro (scene=" + curScene + " inRound=" + flow.InRound + " mainPaused=" + TimeManager.IsPaused(TimeManager.PauseLayer.Main) + ")");
                    }
                    return;
                }

                // Round is NOW truly active in target scene! Freeze immediately at step 0, rehook inputs, strip visuals!
                SkipFirstOrderTimerFreeze(flow, log);
                _autoSkipIntro = false;
                _introTargetScene = null;
                _introSawUnload = false;
                _paused = true;
                _stepping = false;
                if (_headless)
                {
                    Time.captureFramerate = 25;
                    _lastSlimmedScene = curScene;
                    StripVisualsAndAudio();
                }
                Time.fixedDeltaTime = 0.02f;
                SetTimeScaleBoth(0f);
                InputInjector.ForceRehook(log);
                InputInjector.ZeroAllInputs();
                StateExtractor.InvalidateSceneCache();
                if (log != null) log.LogInfo("[OC2Bridge] intro finished -> frozen at playable step 0 (scene=" + curScene + " users=" + GetUserCount() + ")");
            }
            catch (Exception e)
            {
                if (log != null) log.LogWarning("[OC2Bridge] TickIntroSkip warning: " + e.Message);
            }
        }

        public static bool RestartLevel(ManualLogSource log)
        {
            try
            {
                string scene = SceneManager.GetActiveScene().name;
                SkillExecutor.Cancel();
                _paused = false;
                _stepping = false;
                _stepCallback = null;
                _introTargetScene = scene;
                _introSawUnload = false;
                _autoSkipIntro = true;
                Time.captureFramerate = 25;
                Time.fixedDeltaTime = 0.02f;
                SetTimeScaleBoth(6f);
                EnsureTwoPlayerCoop(log);
                MultiplayerController mc = GameUtils.RequireManager<MultiplayerController>();
                if (mc != null) mc.StopSynchronisation();

                EnsureReflection();
                _serverLoadLevel.Invoke(null, new object[] { scene, GameState.LoadKitchen, true, GameState.RunKitchen });
                StateExtractor.InvalidateSceneCache();
                if (log != null) log.LogInfo("[OC2Bridge] level restart issued (scene=" + scene + " 2P users=" + GetUserCount() + ")");
                return true;
            }
            catch (Exception e)
            {
                if (log != null) log.LogWarning("[OC2Bridge] RESET failed: " + e.Message);
                return false;
            }
        }

        public static bool Engage(ManualLogSource log)
        {
            try
            {
                PlayerManager pm = GameUtils.RequireManager<PlayerManager>();
                if (pm.HasPlayer())
                {
                    EnsureTwoPlayerCoop(log);
                    if (log != null) log.LogInfo("[OC2Bridge] already engaged (users=" + GetUserCount() + ")");
                    return true;
                }
                pm.StartGameownerEngagement(ControlPadInput.PadNum.One, null, delegate (GamepadUser user)
                {
                    if (log != null) log.LogInfo("[OC2Bridge] engagement finished, user=" + (user != null));
                    StartScreenFlow ssr = StartScreenFlow.Instance;
                    if (ssr != null && user != null)
                    {
                        MethodInfo m = typeof(StartScreenFlow).GetMethod("OnEngagementFinished",
                            BindingFlags.Instance | BindingFlags.NonPublic);
                        if (m != null) m.Invoke(ssr, new object[] { user });
                    }
                    EnsureTwoPlayerCoop(log);
                });
                return true;
            }
            catch (Exception e)
            {
                if (log != null) log.LogWarning("[OC2Bridge] ENGAGE failed: " + e.Message);
                return false;
            }
        }

        private static bool BootstrapCampaignSession(ManualLogSource log)
        {
            EnsureReflection();
            GameSession session = GameUtils.GetGameSession();
            if (session == null || session.Progress == null
                || session.TypeSettings.Type != GameSession.GameType.Cooperative)
            {
                if (T17FrontendFlow.Instance == null && StartScreenFlow.Instance != null)
                {
                    try
                    {
                        BindingFlags bf = BindingFlags.Instance | BindingFlags.NonPublic;
                        StartScreenFlow ssr = StartScreenFlow.Instance;
                        FieldInfo fSafe = typeof(StartScreenFlow).GetField("m_safeAreaAdjustmentScreen", bf);
                        if (fSafe != null)
                        {
                            SafeAreaAdjusterMenu safeMenu = fSafe.GetValue(ssr) as SafeAreaAdjusterMenu;
                            if (safeMenu != null && safeMenu.gameObject.activeSelf)
                            {
                                safeMenu.Hide();
                                if (log != null) log.LogInfo("[OC2Bridge] auto-dismissed SafeAreaAdjusterMenu; deferring LoadLevel");
                                return false;
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        if (log != null) log.LogWarning("[OC2Bridge] frontend auto-activate warning: " + ex.Message);
                    }
                }
                if (T17FrontendFlow.Instance == null)
                {
                    if (log != null) log.LogWarning("[OC2Bridge] no frontend flow; cannot create session");
                    return false;
                }
                session = T17FrontendFlow.Instance.StartEmptySession(GameSession.GameType.Cooperative, -1);
                if (session == null)
                {
                    if (log != null) log.LogWarning("[OC2Bridge] StartEmptySession returned null");
                    return false;
                }
                session.SaveSlot = 0;
                if (log != null) log.LogInfo("[OC2Bridge] created fresh coop session");
            }

            // Ensure true 2-player local co-op BEFORE broadcasting SetupCoopSession!
            EnsureTwoPlayerCoop(log);

            session.FillShownMetaDialogStatus();
            if (_serverSetupCoop != null)
            {
                _serverSetupCoop.Invoke(null, new object[] { -1, session.Progress.SaveData, session.m_shownMetaDialogs, session.GameModeSessionConfig });
            }
            ServerGameSetup.Mode = GameMode.Campaign;
            if (log != null) log.LogInfo("[OC2Bridge] coop session broadcast, mode=Campaign, users=" + GetUserCount());
            return true;
        }

        private static string _pendingScene;
        private static float _pendingNextTry;
        private static int _pendingTries;

        public static void TickPendingLoad(ManualLogSource log)
        {
            if (_pendingScene == null) return;
            if (Time.realtimeSinceStartup < _pendingNextTry) return;
            if (_pendingTries-- <= 0)
            {
                if (log != null) log.LogWarning("[OC2Bridge] pending LOADLEVEL gave up: " + _pendingScene);
                _pendingScene = null;
                return;
            }
            string scene = _pendingScene;
            _pendingScene = null;
            PlayerManager pm = GameUtils.RequireManager<PlayerManager>();
            if (pm == null || !pm.HasPlayer()) Engage(log);
            if (log != null) log.LogInfo("[OC2Bridge] retrying deferred LOADLEVEL " + scene);
            LoadLevelBySceneName(scene, log);
        }

        public static bool LoadLevelBySceneName(string sceneName, ManualLogSource log)
        {
            try
            {
                string curScene = SceneManager.GetActiveScene().name;
                SkillExecutor.Cancel();
                _paused = false;
                _stepping = false;
                _stepCallback = null;
                GameSession session = GameUtils.GetGameSession();
                if (session == null || session.Progress == null
                    || session.TypeSettings.Type != GameSession.GameType.Cooperative)
                {
                    if (!BootstrapCampaignSession(log))
                    {
                        _pendingScene = sceneName;
                        _pendingNextTry = Time.realtimeSinceStartup + 0.5f;
                        _pendingTries = 40;
                        if (log != null) log.LogInfo("[OC2Bridge] LOADLEVEL deferred, will retry: " + sceneName);
                        return false;
                    }
                    session = GameUtils.GetGameSession();
                }
                else
                {
                    if (ServerGameSetup.Mode != GameMode.Campaign)
                        ServerGameSetup.Mode = GameMode.Campaign;
                    EnsureTwoPlayerCoop(log);
                }

                _introTargetScene = sceneName;
                _introSawUnload = (curScene != sceneName);
                _autoSkipIntro = true;
                Time.captureFramerate = 25;
                Time.fixedDeltaTime = 0.02f;
                SetTimeScaleBoth(6f);

                SceneDirectoryData dir = session.Progress.GetSceneDirectory();
                if (dir == null || dir.Scenes == null)
                {
                    if (log != null) log.LogWarning("[OC2Bridge] LOADLEVEL: no scene directory");
                    return false;
                }

                int matchedEntryIdx = -1;
                SceneDirectoryData.PerPlayerCountDirectoryEntry matchedVariant = null;
                for (int i = 0; i < dir.Scenes.Length; i++)
                {
                    SceneDirectoryData.SceneDirectoryEntry entry = dir.Scenes[i];
                    if (entry == null || entry.SceneVarients == null) continue;
                    // Prefer true 2-player variant if matching sceneName!
                    SceneDirectoryData.PerPlayerCountDirectoryEntry v2 = entry.GetSceneVarient(2);
                    if (v2 != null && v2.SceneName == sceneName)
                    {
                        matchedEntryIdx = i;
                        matchedVariant = v2;
                        break;
                    }
                    for (int v = 0; v < entry.SceneVarients.Length; v++)
                    {
                        SceneDirectoryData.PerPlayerCountDirectoryEntry variant = entry.SceneVarients[v];
                        if (variant != null && variant.SceneName == sceneName)
                        {
                            matchedEntryIdx = i;
                            matchedVariant = variant;
                            if (variant.PlayerCount == 2) break;
                        }
                    }
                    if (matchedVariant != null) break;
                }

                if (matchedVariant != null)
                {
                    GameSession.GameLevelSettings settings = new GameSession.GameLevelSettings();
                    settings.SceneDirectoryVarientEntry = matchedVariant;
                    session.LevelSettings = settings;
                    session.Progress.SaveData.LastLevelEntered = matchedEntryIdx;
                    StateExtractor.InvalidateSceneCache();
                    InvokeServerLoadLevel(sceneName);
                    if (log != null) log.LogInfo("[OC2Bridge] loading 2P level " + sceneName +
                        " (dir=" + matchedEntryIdx + ", varPC=" + matchedVariant.PlayerCount + ", users=" + GetUserCount() + ")");
                    _pendingScene = null;
                    return true;
                }

                if (log != null) log.LogWarning("[OC2Bridge] scene not in directory: " + sceneName);
                return false;
            }
            catch (Exception e)
            {
                if (log != null) log.LogWarning("[OC2Bridge] LOADLEVEL failed: " + e.Message);
                return false;
            }
        }

        public static bool SetPlayerPos(int player, Vector3 pos, ManualLogSource log)
        {
            GameObject[] players = GameObject.FindGameObjectsWithTag("Player");
            Array.Sort(players, delegate (GameObject a, GameObject b)
            {
                return string.CompareOrdinal(a.name, b.name);
            });
            if (player < 0 || player >= players.Length) return false;
            Rigidbody rb = players[player].GetComponent<Rigidbody>();
            if (rb != null)
            {
                rb.velocity = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
                rb.position = pos;
            }
            players[player].transform.position = pos;
            return true;
        }

        private static float _desiredTimeScale = 1f;
        public static float SkillTimeScale = 2.0f; // 12.5Hz Update (dt=0.08s) + 50Hz exact FixedUpdate (0.02s)
        private static bool _paused = false;
        private static bool _headless = false;

        // Legacy primitive lockstep state (kept for backward compatibility)
        private static bool _stepping = false;
        private static float _stepRemaining = 0f;
        private static float _stepWallStart = 0f;
        private static int _stepFrames = 0;
        private static float _stepAccumDt = 0f;
        private static Action<string> _stepCallback = null;

        public static float LastStepMs;
        public static int LastStepFrames;
        public static float LastStepDt;

        public static bool IsPaused { get { return _paused; } }
        public static bool IsStepping { get { return _stepping || SkillExecutor.IsActive; } }
        public static bool IsHeadless { get { return _headless; } }

        public static void SetPaused(bool paused, ManualLogSource log)
        {
            _paused = paused;
            if (!paused) _stepping = false;
            ApplyTimeScale();
            if (log != null) log.LogInfo("[OC2Bridge] paused = " + paused);
        }

        public static void SetPausedSilent(bool paused)
        {
            _paused = paused;
            ApplyTimeScale();
        }

        public static void StartLockstep(float dtGameSec, Action<string> onComplete)
        {
            _autoSkipIntro = false;
            _stepping = true;
            _paused = false;
            _stepRemaining = Mathf.Max(dtGameSec, 0.001f);
            _stepWallStart = Time.realtimeSinceStartup;
            _stepFrames = 0;
            _stepAccumDt = 0f;
            _stepCallback = onComplete;
            ApplyTimeScale();
        }

        public static void TickLockstep(ManualLogSource log)
        {
            if (!_stepping) return;
            float dt = Time.deltaTime;
            _stepFrames++;
            _stepAccumDt += dt;
            _stepRemaining -= dt;
            bool timedOut = (Time.realtimeSinceStartup - _stepWallStart) > 5.0f;
            if (_stepRemaining <= 0.005f || timedOut)
            {
                _stepping = false;
                _paused = true;
                InputInjector.ReleaseEdgeButtons();
                ApplyTimeScale();
                LastStepFrames = _stepFrames;
                LastStepDt = _stepAccumDt;
                Action<string> cb = _stepCallback;
                _stepCallback = null;
                if (cb != null)
                {
                    string json = StateExtractor.CollectStep();
                    LastStepMs = (Time.realtimeSinceStartup - _stepWallStart) * 1000f;
                    cb(json);
                }
                if (timedOut && log != null)
                    log.LogWarning("[OC2Bridge] STEP_SYNC hit 5s wall-clock safety timeout");
            }
        }

        private static string _lastSlimmedScene = "";

        public static void SetHeadless(bool enable, ManualLogSource log)
        {
            _headless = enable;
            try
            {
                Camera[] cams = UnityEngine.Object.FindObjectsOfType<Camera>();
                for (int i = 0; i < cams.Length; i++)
                {
                    if (cams[i] != null) cams[i].enabled = !enable;
                }
                if (enable)
                {
                    QualitySettings.vSyncCount = 0;
                    Application.targetFrameRate = 2000;
                    // 25Hz deterministic Update + 50Hz FixedUpdate when timeScale=1.0 (0.04s per Update, 2x 0.02s PhysX ticks)
                    Time.captureFramerate = 25;
                    QualitySettings.SetQualityLevel(0, false);
                    QualitySettings.masterTextureLimit = 3;
                    QualitySettings.shadows = ShadowQuality.Disable;
                    QualitySettings.softParticles = false;
                    QualitySettings.antiAliasing = 0;
                    AudioListener.pause = true;
                    AudioListener.volume = 0f;
                    _lastSlimmedScene = "";
                    StripVisualsAndAudio();
                }
                else
                {
                    Time.captureFramerate = 0;
                    Application.targetFrameRate = 60;
                    AudioListener.pause = false;
                    AudioListener.volume = 1f;
                }
            }
            catch (Exception e)
            {
                if (log != null) log.LogWarning("[OC2Bridge] SetHeadless warning: " + e.Message);
            }
            if (log != null) log.LogInfo("[OC2Bridge] headless = " + enable);
        }

        public static void StripVisualsAndAudio()
        {
            try
            {
                Camera[] cams = Camera.allCameras;
                for (int i = 0; i < cams.Length; i++)
                    if (cams[i] != null && cams[i].enabled) cams[i].enabled = false;

                Renderer[] rends = UnityEngine.Object.FindObjectsOfType<Renderer>();
                for (int i = 0; i < rends.Length; i++)
                {
                    if (rends[i] == null) continue;
                    rends[i].enabled = false;
                    SkinnedMeshRenderer smr = rends[i] as SkinnedMeshRenderer;
                    if (smr != null) smr.updateWhenOffscreen = false;
                }
                ParticleSystem[] pss = UnityEngine.Object.FindObjectsOfType<ParticleSystem>();
                for (int i = 0; i < pss.Length; i++)
                {
                    if (pss[i] == null) continue;
                    pss[i].Stop(true, ParticleSystemStopBehavior.StopEmittingAndClear);
                    var em = pss[i].emission;
                    em.enabled = false;
                }
                Light[] lights = UnityEngine.Object.FindObjectsOfType<Light>();
                for (int i = 0; i < lights.Length; i++)
                    if (lights[i] != null) lights[i].enabled = false;

                Canvas[] canvases = UnityEngine.Object.FindObjectsOfType<Canvas>();
                for (int i = 0; i < canvases.Length; i++)
                    if (canvases[i] != null) canvases[i].enabled = false;

                AudioSource[] srcs = UnityEngine.Object.FindObjectsOfType<AudioSource>();
                for (int i = 0; i < srcs.Length; i++)
                {
                    if (srcs[i] == null) continue;
                    srcs[i].Stop();
                    srcs[i].enabled = false;
                }
                // Note: AudioListener.pause=true + disabling AudioSources already eliminates 100% of audio CPU.
                // Avoid Resources.FindObjectsOfTypeAll<AudioClip>().UnloadAudioData() here: on Unity 2017 Linux
                // headless FMOD, unloading audio clips mid-scene-transition races with scene teardown (SIGSEGV rc=-11).
            }
            catch { }
        }

        public static void MaintainHeadless()
        {
            if (!_headless || _autoSkipIntro || IsSceneLoading()) return;
            string curScene = SceneManager.GetActiveScene().name;
            if (curScene != _lastSlimmedScene)
            {
                _lastSlimmedScene = curScene;
                StripVisualsAndAudio();
            }
        }

        public static float SetTimeScale(float scale, ManualLogSource log)
        {
            scale = Mathf.Clamp(scale, 0.25f, 25f);
            _desiredTimeScale = scale;
            ApplyTimeScale();
            if (log != null) log.LogInfo("[OC2Bridge] timeScale = " + scale);
            return scale;
        }

        public static void ApplyTimeScale()
        {
            bool isLoading = false;
            try { isLoading = LoadingScreenFlow.IsLoading; } catch { }
            if (_autoSkipIntro || isLoading)
            {
                // Intro skip / scene loading must NEVER be frozen at 0 or reset to 1.0x by TimeManager.Update()!
                Time.captureFramerate = 25;
                Time.fixedDeltaTime = 0.02f;
                SetTimeScaleBoth(6f);
                return;
            }
            if (SkillExecutor.IsActive)
            {
                // Crisp 12.5Hz Update (captureFramerate=25, timeScale=2.0 -> dt=0.08s) + 50Hz FixedUpdate (4 x 0.02s PhysX ticks)
                SetTimeScaleBoth(SkillTimeScale);
                Time.fixedDeltaTime = 0.02f;
                return;
            }
            if (_paused && !_stepping)
            {
                SetTimeScaleBoth(0f);
                return;
            }
            if (_desiredTimeScale == 1f)
            {
                if (Time.timeScale == 0f || _lastSyncedDebugScale != 1f) SetTimeScaleBoth(1f);
                Time.fixedDeltaTime = 0.02f;
                return;
            }
            SetTimeScaleBoth(_desiredTimeScale);
            Time.fixedDeltaTime = 0.02f;
        }
    }
}
