"""Clean TCP client for OC2StateBridge v2 (lockstep, headless, full metadata)."""
from __future__ import annotations

import json
import socket
from typing import Any, Dict, Optional


class BridgeClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765, timeout: float = 15.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._file = None

    def connect(self) -> "BridgeClient":
        self.close()
        self._sock = socket.create_connection((self.host, self.port), self.timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._file = self._sock.makefile("rw", encoding="utf-8", newline="\n")
        return self

    def set_timeout(self, timeout: float) -> None:
        self.timeout = float(timeout)
        if self._sock is not None:
            try:
                self._sock.settimeout(self.timeout)
            except OSError:
                pass

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _cmd(self, line: str) -> str:
        assert self._file is not None, "BridgeClient not connected"
        self._file.write(line + "\n")
        self._file.flush()
        resp = self._file.readline()
        if not resp:
            raise ConnectionError(f"EOF from bridge on port {self.port}")
        return resp.strip()

    def ping(self) -> bool:
        return self._cmd("PING") == "PONG"

    def get_status(self) -> Dict[str, Any]:
        """Ultra-lightweight status probe (ZERO PhysX calls — safe during scene transitions)."""
        return json.loads(self._cmd("GET_STATUS"))

    def get_level_info_fresh(self) -> Dict[str, Any]:
        """Fresh LEVELINFO without triggering PhysX walkability scans."""
        return json.loads(self._cmd("GET_LEVELINFO_FRESH"))

    def setup_2p(self) -> bool:
        """Ensure true 2-Player Local Co-op session (eliminates 5x singleplayer chop penalty)."""
        return self._cmd("SETUP_2P") == "OK"

    def step_skill_2p(
        self,
        op0: int,
        tid0: int,
        dx0: float,
        dz0: float,
        op1: int,
        tid1: int,
        dx1: float,
        dz1: float,
        max_dt: float = 1.0,
    ) -> Dict[str, Any]:
        """1-RTT fused 2-chef 25Hz in-engine pure-geometry skill execution + v4 dynamic snapshot."""
        cmd = (
            f"STEP_SKILL_2P {int(op0)} {int(tid0)} {float(dx0):.3f} {float(dz0):.3f} "
            f"{int(op1)} {int(tid1)} {float(dx1):.3f} {float(dz1):.3f} {float(max_dt):.4f}"
        )
        st = json.loads(self._cmd(cmd))
        # A bridge-side error/timeout reply has no "round": treating it as a state would look like
        # `round_active == False` -> a bogus terminal step with reward -score. Fail loudly instead
        # so the env layer recovers the slot as a truncation.
        if isinstance(st, dict) and "error" in st and "round" not in st:
            raise RuntimeError(f"STEP_SKILL_2P bridge error on port {self.port}: {st.get('error')}")
        return st

    def quit(self) -> bool:
        """Voluntarily terminate the game process via Application.Quit() / Environment.Exit(0)."""
        try:
            return self._cmd("QUIT") == "OK"
        except Exception:
            return False

    def set_paused(self, paused: bool) -> bool:
        return self._cmd(f"PAUSE {1 if paused else 0}") == "OK"

    def set_headless(self, enabled: bool) -> bool:
        return self._cmd(f"HEADLESS {1 if enabled else 0}") == "OK"

    def set_config(self, key: str, value: int | float) -> bool:
        val_s = f"{value:.3f}" if isinstance(value, float) else str(int(value))
        return self._cmd(f"CONFIG {key}={val_s}") == "OK"

    def set_timescale(self, scale: float) -> bool:
        return self._cmd(f"TIMESCALE {float(scale):.3f}") == "OK"

    def set_mode(self, mode: str) -> bool:
        assert mode in ("drive", "sniff")
        return self._cmd(f"MODE {mode}") == "OK"

    def engage(self) -> bool:
        return self._cmd("ENGAGE") == "OK"

    def load_level(self, scene: str) -> bool:
        return self._cmd(f"LOADLEVEL {scene}") == "OK"

    def reset_level(self) -> bool:
        return self._cmd("RESET") == "OK"
