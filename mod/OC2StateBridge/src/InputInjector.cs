using System;
using System.Collections.Generic;
using BepInEx.Logging;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Drives players by swapping their PlayerControls.ControlSchemeData input
    /// slots for plugin-owned implementations. All reads and writes happen on
    /// the Unity main thread.
    ///
    /// v4 fixes:
    ///   - Zero 2-second blind spot after scene loads (ForceRehook + stale-slot check)
    ///   - Respects ClientSessionInteractable (moving platform piloting) where PlayerControls.enabled == false
    ///   - Clean edge button lifecycle controlled by SkillExecutor / EnvControl
    /// </summary>
    public static class InputInjector
    {
        private class Slot
        {
            public NetworkLogicalValue NetMoveX;
            public NetworkLogicalValue NetMoveY;
            public NetworkLogicalButton NetPickup;
            public NetworkLogicalButton NetUse;
            public NetworkLogicalButton NetDash;

            public PluginLogicalValue MoveX = new PluginLogicalValue();
            public PluginLogicalValue MoveY = new PluginLogicalValue();
            public PluginLogicalButton Pickup = new PluginLogicalButton();
            public PluginLogicalButton Use = new PluginLogicalButton();
            public PluginLogicalButton Dash = new PluginLogicalButton();

            public ILogicalValue OrigMoveX;
            public ILogicalValue OrigMoveY;
            public ILogicalButton OrigPickup;
            public ILogicalButton OrigUse;
            public ILogicalButton OrigDash;

            public PlayerControls.ControlSchemeData HookedScheme;
            public PlayerControls Controls;
            public GameObject PlayerObj;
        }

        private static readonly List<Slot> _slots = new List<Slot>();
        private static float _nextScan;
        private static string _lastHookedScene = "";
        private static bool _driveMode = false;

        public static void SetMode(bool drive, ManualLogSource log)
        {
            _driveMode = drive;
            ForceRehook(log);
            for (int i = 0; i < _slots.Count; i++)
            {
                Slot slot = _slots[i];
                PlayerControls.ControlSchemeData scheme = slot.HookedScheme;
                if (scheme == null || slot.OrigMoveX == null) continue;
                if (drive)
                {
                    if (slot.NetMoveX == null) scheme.m_moveX = slot.MoveX;
                    if (slot.NetMoveY == null) scheme.m_moveY = slot.MoveY;
                    if (slot.NetPickup == null) scheme.m_pickupButton = slot.Pickup;
                    if (slot.NetUse == null) scheme.m_worksurfaceUseButton = slot.Use;
                    if (slot.NetDash == null) scheme.m_dashButton = slot.Dash;
                    if (slot.Controls != null && slot.Controls.enabled)
                        slot.Controls.SetDirectlyUnderPlayerControl(true);
                }
                else
                {
                    if (ReferenceEquals(scheme.m_moveX, slot.MoveX)) scheme.m_moveX = slot.OrigMoveX;
                    if (ReferenceEquals(scheme.m_moveY, slot.MoveY)) scheme.m_moveY = slot.OrigMoveY;
                    if (ReferenceEquals(scheme.m_pickupButton, slot.Pickup)) scheme.m_pickupButton = slot.OrigPickup;
                    if (ReferenceEquals(scheme.m_worksurfaceUseButton, slot.Use)) scheme.m_worksurfaceUseButton = slot.OrigUse;
                    if (ReferenceEquals(scheme.m_dashButton, slot.Dash)) scheme.m_dashButton = slot.OrigDash;
                    if (slot.Controls != null && slot.Controls.enabled)
                        slot.Controls.SetDirectlyUnderPlayerControl(i == 0);
                }
            }
            if (log != null) log.LogInfo("[OC2Bridge] input mode = " + (drive ? "drive" : "sniff"));
        }

        /// <summary>Immediately rescan and hook all active players (zero blind spot on scene switch).</summary>
        public static void ForceRehook(ManualLogSource log)
        {
            _nextScan = 0f;
            EnsureHooked(log, true);
        }

        public static void ZeroAllInputs()
        {
            for (int i = 0; i < _slots.Count; i++)
            {
                Slot slot = _slots[i];
                if (slot.NetMoveX != null) slot.NetMoveX.SetValue(0f); else slot.MoveX.Value = 0f;
                if (slot.NetMoveY != null) slot.NetMoveY.SetValue(0f); else slot.MoveY.Value = 0f;
                SetButton(slot, 0, false);
                SetButton(slot, 1, false);
                SetButton(slot, 2, false);
            }
        }

        public static bool NeedsRehook()
        {
            string sc = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name;
            if (sc != _lastHookedScene) return true;
            if (_slots.Count < 2) return true;
            for (int i = 0; i < 2; i++)
            {
                Slot s = _slots[i];
                if (s.PlayerObj == null || s.Controls == null || s.HookedScheme == null) return true;
                if (!ReferenceEquals(s.Controls.ControlScheme, s.HookedScheme)) return true;
                if (_driveMode && s.NetMoveX == null && !ReferenceEquals(s.HookedScheme.m_moveX, s.MoveX)) return true;
            }
            return false;
        }

        /// <summary>Called every frame from Plugin.Update.</summary>
        public static void EnsureHooked(ManualLogSource log)
        {
            EnsureHooked(log, false);
        }

        public static void EnsureHooked(ManualLogSource log, bool force)
        {
            string curScene = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name;
            if (!force && curScene == _lastHookedScene && Time.realtimeSinceStartup < _nextScan && !NeedsRehook())
                return;
            _nextScan = Time.realtimeSinceStartup + 0.5f;

            GameObject[] players;
            try { players = GameObject.FindGameObjectsWithTag("Player"); }
            catch { return; }
            if (players == null || players.Length == 0) return;

            Array.Sort(players, delegate (GameObject a, GameObject b)
            {
                return string.CompareOrdinal(a.name, b.name);
            });

            bool allHooked = true;
            for (int i = 0; i < players.Length; i++)
            {
                if (players[i] == null) { allHooked = false; continue; }
                PlayerControls pc = players[i].GetComponent<PlayerControls>();
                if (pc == null) { allHooked = false; continue; }
                PlayerControls.ControlSchemeData scheme = pc.ControlScheme;
                if (scheme == null) { allHooked = false; continue; }

                while (_slots.Count <= i) _slots.Add(new Slot());
                Slot slot = _slots[i];
                slot.Controls = pc;
                slot.PlayerObj = players[i];

                if (_driveMode && pc.enabled && !pc.GetDirectlyUnderPlayerControl())
                {
                    pc.SetDirectlyUnderPlayerControl(true);
                }

                bool schemeUnchanged = ReferenceEquals(slot.HookedScheme, scheme) && slot.OrigMoveX != null;
                bool alreadyInjected = !_driveMode || slot.NetMoveX != null || ReferenceEquals(scheme.m_moveX, slot.MoveX);
                if (schemeUnchanged && alreadyInjected) continue;

                if (slot.OrigMoveX == null ||
                    (!ReferenceEquals(scheme.m_moveX, slot.MoveX) && !ReferenceEquals(scheme.m_moveX, slot.OrigMoveX)))
                {
                    if (!ReferenceEquals(scheme.m_moveX, slot.MoveX))
                    {
                        slot.OrigMoveX = scheme.m_moveX;
                        slot.OrigMoveY = scheme.m_moveY;
                        slot.OrigPickup = scheme.m_pickupButton;
                        slot.OrigUse = scheme.m_worksurfaceUseButton;
                        slot.OrigDash = scheme.m_dashButton;
                    }
                }

                slot.NetMoveX = scheme.m_moveX as NetworkLogicalValue;
                slot.NetMoveY = scheme.m_moveY as NetworkLogicalValue;
                slot.NetPickup = scheme.m_pickupButton as NetworkLogicalButton;
                slot.NetUse = scheme.m_worksurfaceUseButton as NetworkLogicalButton;
                slot.NetDash = scheme.m_dashButton as NetworkLogicalButton;

                if (_driveMode)
                {
                    if (slot.NetMoveX == null) scheme.m_moveX = slot.MoveX;
                    if (slot.NetMoveY == null) scheme.m_moveY = slot.MoveY;
                    if (slot.NetPickup == null) scheme.m_pickupButton = slot.Pickup;
                    if (slot.NetUse == null) scheme.m_worksurfaceUseButton = slot.Use;
                    if (slot.NetDash == null) scheme.m_dashButton = slot.Dash;
                }

                slot.HookedScheme = scheme;
                if (log != null)
                    log.LogInfo("[OC2Bridge] input hooked for player slot " + i + " (" + players[i].name +
                        ") net=" + (slot.NetMoveX != null) + " mode=" + (_driveMode ? "drive" : "sniff"));
            }
            if (allHooked && players.Length >= 2)
            {
                _lastHookedScene = curScene;
            }
        }

        public static void ApplyAction(string json)
        {
            if (NeedsRehook()) EnsureHooked(null, true);
            Dictionary<string, object> d = JsonParser.ParseObject(json);
            if (d == null) return;

            int player = d.ContainsKey("player") ? Convert.ToInt32(d["player"]) : 0;
            if (player < 0 || player >= _slots.Count) return;
            Slot slot = _slots[player];
            if (_driveMode && slot.Controls != null && slot.Controls.enabled && !slot.Controls.GetDirectlyUnderPlayerControl())
            {
                slot.Controls.SetDirectlyUnderPlayerControl(true);
            }

            if (d.ContainsKey("move"))
            {
                List<object> mv = d["move"] as List<object>;
                if (mv != null && mv.Count >= 2)
                {
                    float x = Convert.ToSingle(mv[0]);
                    float y = Convert.ToSingle(mv[1]);
                    if (slot.NetMoveX != null) slot.NetMoveX.SetValue(x); else slot.MoveX.Value = x;
                    if (slot.NetMoveY != null) slot.NetMoveY.SetValue(y); else slot.MoveY.Value = y;
                }
            }
            if (d.ContainsKey("pickup")) SetButton(slot, 0, Convert.ToBoolean(d["pickup"]));
            if (d.ContainsKey("use")) SetButton(slot, 1, Convert.ToBoolean(d["use"]));
            if (d.ContainsKey("dash")) SetButton(slot, 2, Convert.ToBoolean(d["dash"]));
        }

        /// <summary>Zero-allocation fast action apply (auto-rehooks if scene changed).</summary>
        public static void ApplyFast(int player, float mx, float my, bool pickup, bool use, bool dash)
        {
            if (player >= _slots.Count || NeedsRehook())
            {
                EnsureHooked(null, true);
            }
            if (player < 0 || player >= _slots.Count) return;
            Slot slot = _slots[player];
            if (_driveMode && slot.Controls != null && slot.Controls.enabled && !slot.Controls.GetDirectlyUnderPlayerControl())
            {
                slot.Controls.SetDirectlyUnderPlayerControl(true);
            }
            if (slot.NetMoveX != null) slot.NetMoveX.SetValue(mx); else slot.MoveX.Value = mx;
            if (slot.NetMoveY != null) slot.NetMoveY.SetValue(my); else slot.MoveY.Value = my;
            SetButton(slot, 0, pickup);
            SetButton(slot, 1, use);
            SetButton(slot, 2, dash);
        }

        /// <summary>Apply world XZ direction directly (auto-handles per-level MovementData axis inversion signs!).</summary>
        public static void ApplyWorldMove(int player, float wx, float wz, bool pickup, bool use, bool dash)
        {
            if (player >= _slots.Count || NeedsRehook())
            {
                EnsureHooked(null, true);
            }
            if (player < 0 || player >= _slots.Count) return;
            Slot slot = _slots[player];
            float signX = 1f;
            float signY = 1f;
            if (slot.Controls != null && slot.Controls.Movement != null)
            {
                if (slot.Controls.Movement.XAxisAllignment != PlayerControls.InversionType.Normal) signX = -1f;
                if (slot.Controls.Movement.YAxisAllignment != PlayerControls.InversionType.Normal) signY = -1f;
            }
            // PlayerControlsHelper.GetControlAxis: world_dir = (signX * inputX, -signY * inputY)
            // Note: ServerPilotMovement ignores inversion and reads (moveX, -moveY) directly!
            bool piloting = (slot.Controls != null && !slot.Controls.enabled);
            float inX = piloting ? wx : (wx * signX);
            float inY = piloting ? (-wz) : (-wz * signY);
            ApplyFast(player, inX, inY, pickup, use, dash);
        }

        public static void ReleaseEdgeButtons()
        {
            for (int i = 0; i < _slots.Count; i++)
            {
                SetButton(_slots[i], 0, false);
                SetButton(_slots[i], 2, false);
            }
        }

        private static void SetButton(Slot slot, int which, bool down)
        {
            NetworkLogicalButton net = which == 0 ? slot.NetPickup : which == 1 ? slot.NetUse : slot.NetDash;
            PluginLogicalButton own = which == 0 ? slot.Pickup : which == 1 ? slot.Use : slot.Dash;
            if (net != null) net.SetIsDown(down);
            else own.SetDown(down);
        }
    }

    public class PluginLogicalValue : ILogicalValue
    {
        public float Value;
        public float GetValue() { return Value; }

        public void GetLogicTreeData(out AcyclicGraph<ILogicalElement, LogicalLinkInfo> _tree,
            out AcyclicGraph<ILogicalElement, LogicalLinkInfo>.Node _head)
        {
            _tree = new AcyclicGraph<ILogicalElement, LogicalLinkInfo>(this);
            _head = _tree.GetNode(this);
        }
    }

    public class PluginLogicalButton : ILogicalButton
    {
        private bool _down;
        private bool _justPressed;
        private bool _justReleased;
        private float _downSince;

        public void SetDown(bool down)
        {
            if (down == _down) return;
            _down = down;
            if (down) { _justPressed = true; _downSince = Time.time; }
            else { _justReleased = true; }
        }

        public bool IsDown() { return _down; }

        public bool JustPressed()
        {
            bool v = _justPressed;
            _justPressed = false;
            return v;
        }

        public bool JustReleased()
        {
            bool v = _justReleased;
            _justReleased = false;
            return v;
        }

        public bool HasUnclaimedPressEvent() { return _justPressed; }
        public void ClaimPressEvent() { _justPressed = false; }
        public bool HasUnclaimedReleaseEvent() { return _justReleased; }
        public void ClaimReleaseEvent() { _justReleased = false; }

        public float GetHeldTimeLength()
        {
            return _down ? Time.time - _downSince : 0f;
        }

        public void GetLogicTreeData(out AcyclicGraph<ILogicalElement, LogicalLinkInfo> _tree,
            out AcyclicGraph<ILogicalElement, LogicalLinkInfo>.Node _head)
        {
            _tree = new AcyclicGraph<ILogicalElement, LogicalLinkInfo>(this);
            _head = _tree.GetNode(this);
        }
    }
}
