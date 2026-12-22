using System;
using System.Runtime.InteropServices;
using System.Threading;
using BepInEx;
using BepInEx.Logging;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// BepInEx entry point (v4: 2P Co-op, 25Hz In-Engine Pure-Geometry Skill Executor,
    /// Dynamic Entity & Ego Terrain Extraction, Dedicated Background Deadlock Watchdog).
    /// </summary>
    [BepInPlugin("com.oc2.statebridge", "OC2 State Bridge", "0.4.0")]
    public class Plugin : BaseUnityPlugin
    {
        private StateServer _server;
        private float _nextPassiveCollect;
        private float _maxIdleSec = 300f;
        private float _watchdogSec = 45f;
        private long _lastMainTickTicks = DateTime.UtcNow.Ticks;
        private volatile bool _watchdogRunning = false;
        private Thread _watchdogThread;

        private System.IO.FileStream _recStream;
        private Texture2D _recTex;
        private int _recW;
        private int _recH;

        [DllImport("libc", EntryPoint = "_exit")]
        private static extern void LibcExit(int status);

        /// <summary>
        /// Instant kernel-level process exit that cannot deadlock inside Mono thread/finalizer teardown
        /// and works cleanly under Linux Seccomp:2 (where external kill() is blocked).
        /// </summary>
        internal static void HardExit(int code)
        {
            try
            {
                int p = (int)Environment.OSVersion.Platform;
                if (p == 4 || p == 6 || p == 128)
                {
                    LibcExit(code);
                }
            }
            catch { }
            try { Environment.Exit(code); } catch { }
        }

        private void Awake()
        {
            int port = 8765;
            string envPort = Environment.GetEnvironmentVariable("OC2BRIDGE_PORT");
            if (!string.IsNullOrEmpty(envPort)) int.TryParse(envPort, out port);
            if (Environment.GetEnvironmentVariable("OC2BRIDGE_SLIM") == "1")
            {
                QualitySettings.masterTextureLimit = 3;
                QualitySettings.shadows = ShadowQuality.Disable;
                AudioListener.pause = true;
                AudioListener.volume = 0f;
            }
            string idleEnv = Environment.GetEnvironmentVariable("OC2BRIDGE_MAX_IDLE_SEC");
            if (!string.IsNullOrEmpty(idleEnv))
            {
                float.TryParse(idleEnv, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out _maxIdleSec);
            }
            string wdEnv = Environment.GetEnvironmentVariable("OC2BRIDGE_WATCHDOG_SEC");
            if (!string.IsNullOrEmpty(wdEnv))
            {
                float.TryParse(wdEnv, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out _watchdogSec);
            }

            Interlocked.Exchange(ref _lastMainTickTicks, DateTime.UtcNow.Ticks);
            Logger.LogInfo("[OC2Bridge v4] awake, starting state server on 127.0.0.1:" + port +
                " (watchdog=" + _watchdogSec + "s, idle=" + _maxIdleSec + "s)");
            _server = new StateServer(port, Logger);
            _server.Start();

            // Signal native LD_PRELOAD boot watchdog (liboc2_cpucap.so) that BepInEx & C# watchdog are live!
            try
            {
                string readyFile = Environment.GetEnvironmentVariable("OC2_READY_FILE");
                if (!string.IsNullOrEmpty(readyFile))
                {
                    System.IO.File.WriteAllText(readyFile, port.ToString());
                }
            }
            catch { }

            // Log any unhandled exception on background managed threads via raw stderr ONLY (never BepInEx Logger!)
            AppDomain.CurrentDomain.UnhandledException += delegate (object sender, UnhandledExceptionEventArgs ue)
            {
                try
                {
                    string tname = Thread.CurrentThread != null ? (Thread.CurrentThread.Name ?? "unnamed") : "null";
                    int tid = Thread.CurrentThread != null ? Thread.CurrentThread.ManagedThreadId : -1;
                    Console.Error.WriteLine("[OC2Bridge] UNHANDLED_EX thread=" + tname + "#" + tid + " term=" + ue.IsTerminating + " ex=" + ue.ExceptionObject);
                }
                catch { }
            };

            // Dedicated background heartbeat watchdog: survives Unity main-thread deadlocks
            // and prevents immortal zombies under Seccomp: 2 where kill() is blocked!
            _watchdogRunning = true;
            _watchdogThread = new Thread(WatchdogLoop);
            _watchdogThread.Name = "OC2_Watchdog";
            _watchdogThread.IsBackground = true;
            _watchdogThread.Start();
        }

        private void WatchdogLoop()
        {
            // NEVER call BepInEx Logger from this background thread (not thread-safe -> SIGSEGV on Linux Mono 2.0!).
            try
            {
                while (_watchdogRunning)
                {
                    try { Thread.Sleep(2000); } catch { }
                    if (!_watchdogRunning) break;
                    long now = DateTime.UtcNow.Ticks;

                    // 1. Main-thread deadlock detection (works even if a TCP client is connected!)
                    if (_watchdogSec > 0f)
                    {
                        double stallSec = (now - Interlocked.Read(ref _lastMainTickTicks)) / 10000000.0;
                        if (stallSec > _watchdogSec)
                        {
                            try { if (_server != null) _server.Stop(); } catch { }
                            HardExit(0);
                        }
                    }

                    // 2. Command idle timeout (does NOT reset merely because a dead TCP socket stays open!)
                    if (_maxIdleSec > 0f && _server != null)
                    {
                        double idleCmdSec = (now - _server.LastCommandTicks) / 10000000.0;
                        if (idleCmdSec > _maxIdleSec)
                        {
                            try { if (_server != null) _server.Stop(); } catch { }
                            HardExit(0);
                        }
                    }
                }
            }
            catch { }
        }

        private void Update()
        {
            Interlocked.Exchange(ref _lastMainTickTicks, DateTime.UtcNow.Ticks);

            EnvControl.MaintainHeadless();
            EnvControl.TickIntroSkip(Logger);
            SkillExecutor.Tick(Logger);
            EnvControl.TickLockstep(Logger);

            if (!EnvControl.IsStepping && !EnvControl.IsPaused && !EnvControl.AutoSkipIntro && _server.HasClient
                && Time.realtimeSinceStartup >= _nextPassiveCollect)
            {
                string curScene = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name;
                if (!string.IsNullOrEmpty(curScene) && curScene != "Loading" && curScene != "Boot"
                    && curScene != "Ident" && curScene != "StartScreen")
                {
                    _nextPassiveCollect = Time.realtimeSinceStartup + 0.10f;
                    string json = StateExtractor.Collect(false, false);
                    _server.PublishState(json);
                }
            }

            if (!EnvControl.AutoSkipIntro && !EnvControl.IsSceneLoading())
            {
                InputInjector.EnsureHooked(Logger);
            }
            _server.DrainActions(DispatchCommand);
            _server.DrainSync(DispatchSync);
            EnvControl.TickPendingLoad(Logger);

            // Event-driven ~0%-CPU pause/async-load wait: blocks up to 100ms when paused (or 5ms during LoadLevelAsync
            // so the main thread yields instead of busy-spinning at 2000 FPS) and wakes in <0.05ms on TCP commands!
            if (EnvControl.IsPaused && !EnvControl.IsStepping && !EnvControl.AutoSkipIntro && !_server.HasPendingWork)
            {
                _server.WaitForWork(100);
            }
            else if (EnvControl.IsWaitingAsyncLoad() && !_server.HasPendingWork)
            {
                _server.WaitForWork(5);
            }
            else if (!_server.HasClient && !EnvControl.IsStepping && !EnvControl.AutoSkipIntro && !_server.HasPendingWork)
            {
                _server.WaitForWork(100);
            }
        }

        private void PerformCleanQuit()
        {
            // Do NOT clear _watchdogRunning or call Application.Quit() before HardExit:
            // under Linux Mono + GC_DONT_GC=1, Application.Quit() can deadlock native teardown
            // and suspend managed helper threads, stranding ~1.1GB zombie processes under Seccomp:2.
            try { if (_recStream != null) { _recStream.Flush(); _recStream.Close(); _recStream = null; } } catch { }
            try { if (_server != null) _server.Stop(); } catch { }
            HardExit(0);
        }

        private void DispatchSync(StateServer.SyncRequest req)
        {
            if (req.Command == "GET_STATUS")
            {
                // Ultra-lightweight status probe: ZERO PhysX / ZERO FindObjectsOfType! Safe during scene unload!
                req.Complete(StateExtractor.CollectStatus());
            }
            else if (req.Command == "GET_LEVELINFO_FRESH")
            {
                string li = StateExtractor.CollectLevelInfoSafe();
                _server.PublishLevelInfo(li);
                req.Complete(li);
            }
            else if (req.Command == "GET_V4")
            {
                InputInjector.ForceRehook(Logger);
                System.Text.StringBuilder sb = StateExtractor.CollectStepV4Builder(null);
                _server.CompleteStateFromBuilder(req, sb);
            }
            else if (req.Command == "GET_FRESH")
            {
                string json = StateExtractor.Collect(true);
                _server.PublishState(json);
                _server.PublishStations(StateExtractor.StationsJson);
                _server.PublishLevelInfo(StateExtractor.LevelInfoJson);
                req.Complete(json);
            }
            else if (req.Command.StartsWith("STEP_SKILL_2P "))
            {
                // Format: STEP_SKILL_2P op0 tid0 dx0 dz0 op1 tid1 dx1 dz1 max_dt (zero-alloc ASCII parser)
                int op0, tid0, op1, tid1;
                float dx0, dz0, dx1, dz1, maxDt;
                ParseSkillStep2P(req.Command, out op0, out tid0, out dx0, out dz0, out op1, out tid1, out dx1, out dz1, out maxDt);
                SkillExecutor.StartSkillStepBuilder(op0, tid0, dx0, dz0, op1, tid1, dx1, dz1, maxDt, req, _server, Logger);
            }
            else if (req.Command.StartsWith("STEP_SYNC "))
            {
                float dt = 0.2f;
                float.TryParse(req.Command.Substring(10).Trim(),
                    System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out dt);
                EnvControl.StartLockstep(dt, delegate (string json)
                {
                    _server.PublishState(json);
                    req.Complete(json);
                });
            }
            else if (req.Command.StartsWith("STEP_2P "))
            {
                string[] parts = req.Command.Substring(8).Trim().Split(' ');
                float dt = 0.2f;
                if (parts.Length >= 11)
                {
                    var inv = System.Globalization.CultureInfo.InvariantCulture;
                    float mx0 = float.Parse(parts[0], inv);
                    float my0 = float.Parse(parts[1], inv);
                    bool p0 = parts[2] == "1";
                    bool u0 = parts[3] == "1";
                    bool d0 = parts[4] == "1";
                    float mx1 = float.Parse(parts[5], inv);
                    float my1 = float.Parse(parts[6], inv);
                    bool p1 = parts[7] == "1";
                    bool u1 = parts[8] == "1";
                    bool d1 = parts[9] == "1";
                    dt = float.Parse(parts[10], inv);
                    InputInjector.ApplyFast(0, mx0, my0, p0, u0, d0);
                    InputInjector.ApplyFast(1, mx1, my1, p1, u1, d1);
                }
                EnvControl.StartLockstep(dt, delegate (string json)
                {
                    _server.PublishState(json);
                    req.Complete(json);
                });
            }
            else if (req.Command.StartsWith("REC_START "))
            {
                string path = req.Command.Substring(10).Trim();
                string recResp;
                try
                {
                    if (_recStream != null) { _recStream.Close(); _recStream = null; }
                    string dir = System.IO.Path.GetDirectoryName(path);
                    if (!string.IsNullOrEmpty(dir)) System.IO.Directory.CreateDirectory(dir);
                    _recStream = new System.IO.FileStream(path, System.IO.FileMode.Create, System.IO.FileAccess.Write, System.IO.FileShare.Read, 1024 * 1024);
                    recResp = "OK";
                }
                catch (Exception e) { recResp = "ERR " + e.Message; }
                req.Complete(recResp);
            }
            else if (req.Command == "REC_STOP")
            {
                if (_recStream != null) { _recStream.Flush(); _recStream.Close(); _recStream = null; }
                req.Complete("OK");
            }
            else if (req.Command == "REC_FRAME")
            {
                StartCoroutine(CaptureFrameCoroutine(req, null));
            }
            else if (req.Command.StartsWith("SCREENSHOT "))
            {
                string path = req.Command.Substring(11).Trim();
                StartCoroutine(CaptureFrameCoroutine(req, path));
            }
            else
            {
                req.Complete("{\"error\":\"unknown sync\"}");
            }
        }

        private System.Collections.IEnumerator CaptureFrameCoroutine(StateServer.SyncRequest req, string singlePath)
        {
            yield return new WaitForEndOfFrame();
            string capResp;
            try
            {
                int w = Screen.width;
                int h = Screen.height;
                if (_recTex == null || _recW != w || _recH != h)
                {
                    if (_recTex != null) UnityEngine.Object.Destroy(_recTex);
                    _recTex = new Texture2D(w, h, TextureFormat.RGB24, false);
                    _recW = w;
                    _recH = h;
                }
                _recTex.ReadPixels(new Rect(0, 0, w, h), 0, 0, false);
                _recTex.Apply(false, false);
                byte[] jpg = ImageConversion.EncodeToJPG(_recTex, 88);
                if (!string.IsNullOrEmpty(singlePath))
                {
                    string dir = System.IO.Path.GetDirectoryName(singlePath);
                    if (!string.IsNullOrEmpty(dir)) System.IO.Directory.CreateDirectory(dir);
                    System.IO.File.WriteAllBytes(singlePath, jpg);
                }
                else if (_recStream != null)
                {
                    _recStream.Write(jpg, 0, jpg.Length);
                }
                capResp = "OK " + w + " " + h + " " + jpg.Length;
            }
            catch (Exception e) { capResp = "ERR " + e.Message; }
            req.Complete(capResp);
        }

        private void DispatchCommand(string cmd)
        {
            if (cmd == "@RESET")
            {
                EnvControl.RestartLevel(Logger);
            }
            else if (cmd == "@QUIT")
            {
                Logger.LogInfo("[OC2Bridge] QUIT requested, shutting down cleanly...");
                PerformCleanQuit();
            }
            else if (cmd == "@ENGAGE")
            {
                EnvControl.Engage(Logger);
            }
            else if (cmd == "@SETUP_2P")
            {
                EnvControl.EnsureTwoPlayerCoop(Logger);
            }
            else if (cmd.StartsWith("@TIMESCALE "))
            {
                float scale;
                if (float.TryParse(cmd.Substring(11),
                        System.Globalization.NumberStyles.Float,
                        System.Globalization.CultureInfo.InvariantCulture, out scale))
                    EnvControl.SetTimeScale(scale, Logger);
            }
            else if (cmd.StartsWith("@LOADLEVEL "))
            {
                EnvControl.LoadLevelBySceneName(cmd.Substring(11).Trim(), Logger);
            }
            else if (cmd.StartsWith("@PAUSE "))
            {
                EnvControl.SetPaused(cmd.Substring(7).Trim() == "1", Logger);
            }
            else if (cmd.StartsWith("@HEADLESS "))
            {
                EnvControl.SetHeadless(cmd.Substring(10).Trim() == "1", Logger);
            }
            else if (cmd.StartsWith("@CONFIG "))
            {
                string[] kv = cmd.Substring(8).Trim().Split('=');
                if (kv.Length == 2)
                {
                    int iv = 0;
                    int.TryParse(kv[1], out iv);
                    if (kv[0] == "capture_fps") Time.captureFramerate = iv;
                    else if (kv[0] == "skill_timescale")
                    {
                        float fv = 2.0f;
                        if (float.TryParse(kv[1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out fv))
                            EnvControl.SkillTimeScale = Mathf.Clamp(fv, 1.0f, 3.0f);
                    }
                    Logger.LogInfo("[OC2Bridge] config " + kv[0] + "=" + kv[1]);
                }
            }
            else if (cmd.StartsWith("@MODE "))
            {
                InputInjector.SetMode(cmd.Substring(6).Trim() == "drive", Logger);
            }
            else if (cmd.StartsWith("@SETPOS "))
            {
                string[] parts = cmd.Substring(8).Split(' ');
                if (parts.Length == 4)
                {
                    int p = int.Parse(parts[0]);
                    Vector3 pos = new Vector3(
                        float.Parse(parts[1], System.Globalization.CultureInfo.InvariantCulture),
                        float.Parse(parts[2], System.Globalization.CultureInfo.InvariantCulture),
                        float.Parse(parts[3], System.Globalization.CultureInfo.InvariantCulture));
                    EnvControl.SetPlayerPos(p, pos, Logger);
                }
            }
            else
            {
                InputInjector.ApplyAction(cmd);
            }
        }

        private void OnDestroy()
        {
            _watchdogRunning = false;
            if (_recStream != null) { _recStream.Close(); _recStream = null; }
            if (_recTex != null) { UnityEngine.Object.Destroy(_recTex); _recTex = null; }
            if (_server != null) _server.Stop();
        }

        private static bool TryParseIntToken(string s, ref int pos, out int val)
        {
            val = 0;
            int n = s.Length;
            while (pos < n && s[pos] == ' ') pos++;
            if (pos >= n) return false;
            bool neg = false;
            if (s[pos] == '-') { neg = true; pos++; }
            else if (s[pos] == '+') { pos++; }
            int start = pos;
            long acc = 0;
            while (pos < n)
            {
                char c = s[pos];
                if (c < '0' || c > '9') break;
                acc = acc * 10 + (c - '0');
                pos++;
            }
            if (pos == start) return false;
            val = (int)(neg ? -acc : acc);
            return true;
        }

        private static bool TryParseFloatToken(string s, ref int pos, out float val)
        {
            val = 0f;
            int n = s.Length;
            while (pos < n && s[pos] == ' ') pos++;
            if (pos >= n) return false;
            bool neg = false;
            if (s[pos] == '-') { neg = true; pos++; }
            else if (s[pos] == '+') { pos++; }
            int start = pos;
            double acc = 0.0;
            while (pos < n)
            {
                char c = s[pos];
                if (c < '0' || c > '9') break;
                acc = acc * 10.0 + (c - '0');
                pos++;
            }
            if (pos < n && s[pos] == '.')
            {
                pos++;
                double frac = 0.1;
                while (pos < n)
                {
                    char c = s[pos];
                    if (c < '0' || c > '9') break;
                    acc += (c - '0') * frac;
                    frac *= 0.1;
                    pos++;
                }
            }
            if (pos < n && (s[pos] == 'e' || s[pos] == 'E')) return false;
            if (pos == start) return false;
            val = (float)(neg ? -acc : acc);
            return true;
        }

        private static void ParseSkillStep2P(
            string cmd,
            out int op0, out int tid0, out float dx0, out float dz0,
            out int op1, out int tid1, out float dx1, out float dz1, out float maxDt)
        {
            op0 = 0; tid0 = 0; op1 = 0; tid1 = 0;
            dx0 = 0f; dz0 = 0f; dx1 = 0f; dz1 = 0f; maxDt = 1.0f;
            int pos = 14;
            if (TryParseIntToken(cmd, ref pos, out op0) &&
                TryParseIntToken(cmd, ref pos, out tid0) &&
                TryParseFloatToken(cmd, ref pos, out dx0) &&
                TryParseFloatToken(cmd, ref pos, out dz0) &&
                TryParseIntToken(cmd, ref pos, out op1) &&
                TryParseIntToken(cmd, ref pos, out tid1) &&
                TryParseFloatToken(cmd, ref pos, out dx1) &&
                TryParseFloatToken(cmd, ref pos, out dz1) &&
                TryParseFloatToken(cmd, ref pos, out maxDt))
            {
                return;
            }
            string[] parts = cmd.Substring(14).Trim().Split(' ');
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            if (parts.Length >= 9)
            {
                int.TryParse(parts[0], out op0);
                int.TryParse(parts[1], out tid0);
                float.TryParse(parts[2], System.Globalization.NumberStyles.Float, inv, out dx0);
                float.TryParse(parts[3], System.Globalization.NumberStyles.Float, inv, out dz0);
                int.TryParse(parts[4], out op1);
                int.TryParse(parts[5], out tid1);
                float.TryParse(parts[6], System.Globalization.NumberStyles.Float, inv, out dx1);
                float.TryParse(parts[7], System.Globalization.NumberStyles.Float, inv, out dz1);
                float.TryParse(parts[8], System.Globalization.NumberStyles.Float, inv, out maxDt);
            }
        }

        private void LateUpdate()
        {
            if (EnvControl.AutoSkipIntro) EnvControl.TickIntroSkip(Logger);
            EnvControl.ApplyTimeScale();
        }
    }
}
