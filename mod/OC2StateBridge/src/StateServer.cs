using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using BepInEx.Logging;

namespace OC2StateBridge
{
    /// <summary>
    /// Low-latency TCP bridge server (v4: adds GET_STATUS, GET_V4, STEP_SKILL_2P, SETUP_2P,
    /// and thread-safe activity timestamp for background deadlock/idle watchdog).
    /// </summary>
    public class StateServer
    {
        private readonly int _port;
        private readonly ManualLogSource _log;
        private TcpListener _listener;
        private Thread _acceptThread;
        private volatile bool _running;
        private volatile int _clientCount;
        private long _lastCommandTicks = DateTime.UtcNow.Ticks;

        public bool HasClient { get { return _clientCount > 0; } }
        public long LastCommandTicks { get { return Interlocked.Read(ref _lastCommandTicks); } }

        public bool HasPendingWork
        {
            get
            {
                lock (_actionLock)
                {
                    return _pendingActions.Count > 0 || _pendingSync.Count > 0;
                }
            }
        }

        private readonly object _stateLock = new object();
        private readonly UTF8Encoding _stateUtf8 = new UTF8Encoding(false);
        private char[] _stateCharBuf = new char[32768];
        private byte[] _latestStateBytes = new byte[65536];
        private int _latestStateLen = 0;
        private string _latestState = "{}";
        private string _latestStations = "{}";
        private string _latestLevelInfo = "{}";

        private readonly object _actionLock = new object();
        private readonly Queue<string> _pendingActions = new Queue<string>();
        private readonly List<string> _drainActionsBuf = new List<string>(16);
        private readonly List<SyncRequest> _drainSyncBuf = new List<SyncRequest>(8);

        /// <summary>
        /// Pure managed Monitor wait (ZERO Mono 2.0 Linux WAPI AutoResetEvent/ManualResetEvent handles!).
        /// Under GC_DONT_GC=1 + MONO_DISABLE_SHM=1, WAPI WaitHandles leaked and deadlocked TCP threads!
        /// </summary>
        public void WaitForWork(int timeoutMs)
        {
            if (!_running) return;
            lock (_actionLock)
            {
                if (_running && _pendingActions.Count == 0 && _pendingSync.Count == 0)
                {
                    try { Monitor.Wait(_actionLock, timeoutMs); } catch { }
                }
            }
        }

        private void EnqueueAction(string cmd)
        {
            lock (_actionLock)
            {
                _pendingActions.Enqueue(cmd);
                Monitor.PulseAll(_actionLock);
            }
        }

        private void EnqueueSync(SyncRequest req)
        {
            lock (_actionLock)
            {
                _pendingSync.Enqueue(req);
                Monitor.PulseAll(_actionLock);
            }
        }

        public class SyncRequest
        {
            public string Command;
            public string Response;
            public bool UseLatestStateBytes;
            // Set by the TCP thread when it gave up waiting: the main thread must NOT start executing it
            // (otherwise a stale STEP/STATUS would run later and its reply could be mistaken for the next one).
            public volatile bool Abandoned;
            private readonly object _doneLock = new object();
            private bool _done;

            public void Complete(string response)
            {
                lock (_doneLock)
                {
                    Response = response;
                    UseLatestStateBytes = false;
                    _done = true;
                    Monitor.PulseAll(_doneLock);
                }
            }

            public void CompleteWithLatestStateBytes()
            {
                lock (_doneLock)
                {
                    Response = null;
                    UseLatestStateBytes = true;
                    _done = true;
                    Monitor.PulseAll(_doneLock);
                }
            }

            public bool WaitDone(int timeoutMs)
            {
                lock (_doneLock)
                {
                    if (_done) return true;
                    long deadline = DateTime.UtcNow.Ticks + (long)timeoutMs * 10000L;
                    while (!_done)
                    {
                        int remMs = (int)((deadline - DateTime.UtcNow.Ticks) / 10000L);
                        if (remMs <= 0) return _done;
                        try { Monitor.Wait(_doneLock, remMs); }
                        catch { return _done; }
                    }
                    return true;
                }
            }
        }
        private readonly Queue<SyncRequest> _pendingSync = new Queue<SyncRequest>();

        public StateServer(int port, ManualLogSource log)
        {
            _port = port;
            _log = log;
        }

        public void Start()
        {
            _running = true;
            Interlocked.Exchange(ref _lastCommandTicks, DateTime.UtcNow.Ticks);
            _acceptThread = new Thread(AcceptLoop);
            _acceptThread.Name = "OC2_Accept";
            _acceptThread.IsBackground = true;
            _acceptThread.Start();
        }

        public void Stop()
        {
            _running = false;
            lock (_actionLock)
            {
                Monitor.PulseAll(_actionLock);
            }
            try { if (_listener != null) _listener.Stop(); } catch { }
        }

        public void PublishState(string json)
        {
            lock (_stateLock)
            {
                _latestState = json;
                _latestStateLen = 0;
            }
        }

        /// <summary>
        /// Zero-string UTF-8 snapshot publish + completion directly from StateExtractor's reusable StringBuilder
        /// (eliminates ~30KB/step leaked UTF-16 string allocation under GC_DONT_GC=1).
        /// </summary>
        public void CompleteStateFromBuilder(SyncRequest req, StringBuilder sb)
        {
            int len = sb != null ? sb.Length : 0;
            lock (_stateLock)
            {
                if (len > _stateCharBuf.Length)
                    _stateCharBuf = new char[Math.Max(len, _stateCharBuf.Length * 2)];
                if (len > 0) sb.CopyTo(0, _stateCharBuf, 0, len);
                int maxBytes = _stateUtf8.GetMaxByteCount(len) + 1;
                if (maxBytes > _latestStateBytes.Length)
                    _latestStateBytes = new byte[Math.Max(maxBytes, _latestStateBytes.Length * 2)];
                int n = len > 0 ? _stateUtf8.GetBytes(_stateCharBuf, 0, len, _latestStateBytes, 0) : 0;
                _latestStateBytes[n++] = (byte)'\n';
                _latestStateLen = n;
            }
            if (req != null) req.CompleteWithLatestStateBytes();
        }

        private void WriteLatestStateFast(NetworkStream stream, UTF8Encoding enc, ref byte[] txBuf)
        {
            int n;
            string fallback = null;
            lock (_stateLock)
            {
                n = _latestStateLen;
                if (n > 0)
                {
                    if (txBuf.Length < n) txBuf = new byte[Math.Max(n, txBuf.Length * 2)];
                    Buffer.BlockCopy(_latestStateBytes, 0, txBuf, 0, n);
                }
                else
                {
                    fallback = _latestState;
                }
            }
            if (n > 0)
            {
                stream.Write(txBuf, 0, n);
            }
            else
            {
                WriteLineFast(stream, enc, fallback, ref txBuf);
            }
        }

        public void PublishStations(string json)
        {
            lock (_stateLock) { _latestStations = json; }
        }

        public void PublishLevelInfo(string json)
        {
            lock (_stateLock) { _latestLevelInfo = json; }
        }

        public void DrainSync(Action<SyncRequest> handle)
        {
            _drainSyncBuf.Clear();
            lock (_actionLock)
            {
                while (_pendingSync.Count > 0)
                {
                    _drainSyncBuf.Add(_pendingSync.Dequeue());
                }
            }
            for (int i = 0; i < _drainSyncBuf.Count; i++)
            {
                SyncRequest req = _drainSyncBuf[i];
                if (req.Abandoned) continue;
                try { handle(req); }
                catch (Exception e)
                {
                    _log.LogError("[OC2Bridge] sync req failed: " + e.Message);
                    req.Complete("{\"error\":\"" + e.Message.Replace("\"", "'") + "\"}");
                }
            }
            _drainSyncBuf.Clear();
        }

        public void DrainActions(Action<string> apply)
        {
            _drainActionsBuf.Clear();
            lock (_actionLock)
            {
                while (_pendingActions.Count > 0)
                {
                    _drainActionsBuf.Add(_pendingActions.Dequeue());
                }
            }
            for (int i = 0; i < _drainActionsBuf.Count; i++)
            {
                string line = _drainActionsBuf[i];
                try { apply(line); }
                catch (Exception e) { _log.LogError("[OC2Bridge] action apply failed: " + e.Message); }
            }
            _drainActionsBuf.Clear();
        }

        private void AcceptLoop()
        {
            // NEVER call BepInEx _log.Log*() from background threads: BepInEx 5 LogListenerCollection / UnityLogListener
            // is NOT thread-safe and throws NullReferenceException -> mono_thread_exit -> pthread_exit -> _Unwind_ForcedUnwind SIGSEGV (rc=-11)!
            try
            {
                try
                {
                    _listener = new TcpListener(IPAddress.Loopback, _port);
                    // On Linux, allow immediate rebinding of our own transient TIME_WAIT port after clean restart / RSS recycle
                    // (Linux STILL rejects binding a port actively held by a live/zombie LISTEN process with EADDRINUSE!).
                    int plat = (int)Environment.OSVersion.Platform;
                    if (plat == 4 || plat == 6 || plat == 128)
                    {
                        _listener.Server.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                    }
                    _listener.Start();
                }
                catch
                {
                    Plugin.HardExit(2);
                    return;
                }

                while (_running)
                {
                    TcpClient client = null;
                    try
                    {
                        client = _listener.AcceptTcpClient();
                    }
                    catch
                    {
                        if (!_running) break;
                        try { Thread.Sleep(50); } catch { }
                        continue;
                    }
                    if (client == null) continue;
                    TcpClient accepted = client;
                    try
                    {
                        Thread t = new Thread(delegate () { HandleClient(accepted); });
                        t.Name = "OC2_Client";
                        t.IsBackground = true;
                        t.Start();
                    }
                    catch
                    {
                        try { accepted.Close(); } catch { }
                    }
                }
            }
            catch { }
        }

        private static void WriteLineFast(NetworkStream stream, UTF8Encoding enc, string text, ref byte[] buf)
        {
            if (text == null) text = "";
            int maxBytes = enc.GetMaxByteCount(text.Length) + 1;
            if (buf.Length < maxBytes) buf = new byte[Math.Max(maxBytes, buf.Length * 2)];
            int n = enc.GetBytes(text, 0, text.Length, buf, 0);
            buf[n++] = (byte)'\n';
            stream.Write(buf, 0, n);
        }

        private void HandleClient(TcpClient client)
        {
            Interlocked.Increment(ref _clientCount);
            try
            {
                client.NoDelay = true;
                using (client)
                using (NetworkStream stream = client.GetStream())
                {
                    UTF8Encoding enc = new UTF8Encoding(false);
                    StreamReader reader = new StreamReader(stream, enc, false, 4096);
                    byte[] txBuf = new byte[65536];

                    string line;
                    while (_running && (line = reader.ReadLine()) != null)
                    {
                        Interlocked.Exchange(ref _lastCommandTicks, DateTime.UtcNow.Ticks);

                        if (line == "GET")
                        {
                            WriteLatestStateFast(stream, enc, ref txBuf);
                        }
                        else if (line == "STATIONS")
                        {
                            string stations;
                            lock (_stateLock) { stations = _latestStations; }
                            WriteLineFast(stream, enc, stations, ref txBuf);
                        }
                        else if (line == "LEVELINFO")
                        {
                            string info;
                            lock (_stateLock) { info = _latestLevelInfo; }
                            WriteLineFast(stream, enc, info, ref txBuf);
                        }
                        else if (line == "GET_STATUS" || line == "GET_V4" || line == "GET_FRESH" || line == "GET_LEVELINFO_FRESH"
                                 || line.StartsWith("STEP_SYNC ") || line.StartsWith("STEP_2P ")
                                 || line.StartsWith("STEP_SKILL_2P ")
                                 || line.StartsWith("REC_START ") || line == "REC_FRAME" || line == "REC_STOP"
                                 || line.StartsWith("SCREENSHOT "))
                        {
                            // Fresh request object per command: a timed-out request can never complete into
                            // (and desynchronize) the reply slot of the following command.
                            SyncRequest req = new SyncRequest { Command = line };
                            EnqueueSync(req);
                            bool ok = req.WaitDone(15000);
                            if (!ok)
                            {
                                req.Abandoned = true;
                                WriteLineFast(stream, enc, "{\"error\":\"timeout\"}", ref txBuf);
                            }
                            else if (req.UseLatestStateBytes)
                            {
                                WriteLatestStateFast(stream, enc, ref txBuf);
                            }
                            else
                            {
                                WriteLineFast(stream, enc, req.Response ?? "{\"error\":\"timeout\"}", ref txBuf);
                            }
                        }
                        else if (line.StartsWith("PAUSE ") || line.StartsWith("HEADLESS ") || line.StartsWith("CONFIG "))
                        {
                            EnqueueAction("@" + line);
                            WriteLineFast(stream, enc, "OK", ref txBuf);
                        }
                        else if (line.StartsWith("ACTION "))
                        {
                            EnqueueAction(line.Substring(7));
                            WriteLineFast(stream, enc, "OK", ref txBuf);
                        }
                        else if (line == "RESET" || line == "ENGAGE" || line == "SETUP_2P")
                        {
                            EnqueueAction("@" + line);
                            WriteLineFast(stream, enc, "OK", ref txBuf);
                        }
                        else if (line.StartsWith("TIMESCALE ") || line.StartsWith("LOADLEVEL ")
                                 || line.StartsWith("SETPOS ") || line.StartsWith("MODE "))
                        {
                            EnqueueAction("@" + line);
                            WriteLineFast(stream, enc, "OK", ref txBuf);
                        }
                        else if (line == "PING")
                        {
                            WriteLineFast(stream, enc, "PONG", ref txBuf);
                        }
                        else if (line == "TIMING")
                        {
                            string tstr = string.Format(
                                System.Globalization.CultureInfo.InvariantCulture,
                                "{{\"step_ms\":{0:F2},\"collect_ms\":{1:F2},\"frames\":{2},\"dt\":{3:F4},\"target_fps\":{4},\"capture_fps\":{5},\"users\":{6},\"reach_ms\":{7:F2},\"pl_ms\":{8:F2},\"it_ms\":{9:F2},\"st_ms\":{10:F2},\"ego_ms\":{11:F2}}}",
                                EnvControl.LastStepMs, StateExtractor.LastCollectMs, EnvControl.LastStepFrames,
                                EnvControl.LastStepDt, UnityEngine.Application.targetFrameRate, UnityEngine.Time.captureFramerate,
                                EnvControl.GetUserCount(), StateExtractor.LastReachMs, StateExtractor.LastPlayersMs,
                                StateExtractor.LastItemsMs, StateExtractor.LastStationsMs, StateExtractor.LastEgoMs);
                            WriteLineFast(stream, enc, tstr, ref txBuf);
                        }
                        else if (line == "QUIT")
                        {
                            WriteLineFast(stream, enc, "OK", ref txBuf);
                            try { stream.Flush(); } catch { }
                            EnqueueAction("@QUIT");
                            // Hard-exit safety net in case Unity's main thread is blocked during QUIT!
                            Thread qt = new Thread(delegate ()
                            {
                                try { Thread.Sleep(150); } catch { }
                                Plugin.HardExit(0);
                            });
                            qt.IsBackground = true;
                            qt.Start();
                            break;
                        }
                        else
                        {
                            WriteLineFast(stream, enc, "ERR unknown command", ref txBuf);
                        }
                    }
                }
            }
            catch
            {
                // Swallow client disconnect / socket reset silently without touching non-thread-safe BepInEx Logger!
            }
            finally
            {
                try { Interlocked.Decrement(ref _clientCount); } catch { }
            }
        }
    }
}
