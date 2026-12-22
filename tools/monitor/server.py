#!/usr/bin/env python3
"""Read-only training monitor.

Serves the static dashboard from ~/overcooked-agent/monitor, maps
/metrics.jsonl to the *newest* run directory, and parses the per-scene
[Scene Audit] blocks out of the newest training log for /scene_audit.json.

Bind is 127.0.0.1 only; reach it through an SSH tunnel:
    ssh -L 8088:127.0.0.1:8088 a100
    open http://127.0.0.1:8088/dashboard.html
"""
import glob
import gzip
import http.server
import json
import os
import re
import sys
import threading
import time

ROOT = os.path.expanduser("~/overcooked-agent")
MON = os.path.join(ROOT, "monitor")
LOG_DIR = os.path.join(ROOT, "logs")

AUDIT_RE = re.compile(r"\[Scene Audit @ upd\s+(\d+)")
SCENE_RE = re.compile(
    r"^\s+(\S+)\s*\|\s*samp=\s*([\d.]+)%\s+ema=\s*(-?[\d.]+)\s+"
    r"(?:succ=\s*([\d.]+)\s+)?(?:dEMA=\s*(-?[\d.]+)\s+)?del=\s*([\d.]+)\(\s*(\d+)ep\)"
)
FIELDS = {
    "hobPot": re.compile(r"hobPot=\s*([\d.]+)%"),
    "ckd": re.compile(r"ckd=\s*([\d.]+)%"),
    "cPl": re.compile(r"cPl=\s*([\d.]+)%"),
    "pl2": re.compile(r"pl2=\s*([\d.]+)%"),
    "pl3": re.compile(r"pl3=\s*([\d.]+)%"),
    "plat": re.compile(r"plat=\s*([\d.]+)%"),
    "stl": re.compile(r"stl=\s*([\d.]+)%"),
    "fall": re.compile(r"fall=\s*(\d+)"),
    "incap": re.compile(r"incap=\s*([\d.]+)%"),
    "cd": re.compile(r"cd=\s*([\d.]+)%"),
    "dt": re.compile(r"dt=\s*([\d.]+)s"),
    "b_int": re.compile(r"b_int=\s*([\d.]+)"),
}


RESUME_RE = re.compile(r"^\s*resume_ckpt:\s*['\"]?([^'\"#\n]+?)['\"]?\s*$")
TOTAL_STEPS_RE = re.compile(r"^\s*total_steps:\s*(\d+)\s*$")


def read_total_steps(metrics_path):
    if not metrics_path:
        return None
    cfg_path = os.path.join(os.path.dirname(metrics_path), "config.yaml")
    try:
        with open(cfg_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = TOTAL_STEPS_RE.match(line)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return None


def newest_run_dir():
    cfgs = glob.glob(os.path.join(ROOT, "runs", "*", "config.yaml"))
    if cfgs:
        return os.path.dirname(max(cfgs, key=os.path.getmtime))
    m = newest_metrics()
    return os.path.dirname(m) if m else None


def newest_metrics():
    runs = glob.glob(os.path.join(ROOT, "runs", "*", "metrics.jsonl"))
    return max(runs, key=os.path.getmtime) if runs else None


def metrics_chain(latest_path):
    """Walk config.yaml `resume_ckpt` links backwards to stitch hot-resumed runs chronologically."""
    chain = []
    seen = set()
    cur = os.path.abspath(latest_path)
    for _ in range(16):
        if cur in seen or not os.path.isfile(cur):
            break
        seen.add(cur)
        chain.append(cur)
        cfg_path = os.path.join(os.path.dirname(cur), "config.yaml")
        if not os.path.isfile(cfg_path):
            break
        parent_ckpt = None
        try:
            with open(cfg_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = RESUME_RE.match(line)
                    if m:
                        val = m.group(1).strip()
                        if val and val.lower() not in ("null", "none", "~"):
                            parent_ckpt = val
                        break
        except OSError:
            break
        if not parent_ckpt:
            break
        if not os.path.isabs(parent_ckpt):
            parent_ckpt = os.path.join(ROOT, parent_ckpt)
        cur = os.path.abspath(os.path.join(os.path.dirname(parent_ckpt), "metrics.jsonl"))
    chain.reverse()
    return chain


def _read_metrics_by_upd(path):
    by_upd = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                u = obj.get("update")
                if u is None:
                    continue
                by_upd[int(u)] = s
    except OSError:
        pass
    return by_upd


def load_stitched_metrics(latest_path):
    chain = metrics_chain(latest_path)
    if len(chain) == 1:
        with open(latest_path, "rb") as f:
            return f.read()
    by_upd = {}
    for p in chain:
        seg = _read_metrics_by_upd(p)
        if not seg:
            continue
        first_u = min(seg.keys())
        # Prune any abandoned future updates from a parent run when branching back from a mid-run ckpt.
        for u in [k for k in by_upd if k >= first_u]:
            del by_upd[u]
        by_upd.update(seg)
    order = sorted(by_upd.keys())
    return ("\n".join(by_upd[u] for u in order) + "\n").encode("utf-8")


def stitched_audits(latest_metrics_path, max_audits=60, active_run_dir=None):
    """Merge [Scene Audit] blocks across all logs belonging to the current resume chain."""
    chain = metrics_chain(latest_metrics_path) if (latest_metrics_path and os.path.isfile(latest_metrics_path)) else []
    min_mtime = 0.0
    if chain:
        first_cfg = os.path.join(os.path.dirname(chain[0]), "config.yaml")
        try:
            min_mtime = os.path.getmtime(first_cfg) - 10.0
        except OSError:
            min_mtime = 0.0
    elif active_run_dir:
        first_cfg = os.path.join(active_run_dir, "config.yaml")
        try:
            min_mtime = os.path.getmtime(first_cfg) - 10.0
        except OSError:
            min_mtime = 0.0
    latest_first_u = None
    latest_max_u = None
    if latest_metrics_path and os.path.isfile(latest_metrics_path):
        latest_seg = _read_metrics_by_upd(latest_metrics_path)
        if latest_seg:
            latest_first_u = min(latest_seg.keys())
            latest_max_u = max(latest_seg.keys())
    logs = sorted(glob.glob(os.path.join(LOG_DIR, "*.log")), key=os.path.getmtime)
    if min_mtime > 0.0:
        logs = [p for p in logs if os.path.getmtime(p) >= min_mtime]
    elif logs:
        logs = [logs[-1]]
    by_upd = {}
    last_idx = len(logs) - 1
    for idx, lp in enumerate(logs):
        try:
            auds = parse_audits(lp, max_audits=200)
        except OSError:
            continue
        if not auds:
            continue
        if idx < last_idx and latest_first_u is not None:
            auds = [a for a in auds if a["upd"] < latest_first_u]
            if not auds:
                continue
        first_au = min(a["upd"] for a in auds)
        for u in [k for k in by_upd if k >= first_au]:
            del by_upd[u]
        for a in auds:
            by_upd[a["upd"]] = a
    if latest_max_u is not None:
        for u in [k for k in by_upd if k > latest_max_u]:
            del by_upd[u]
    audits = [by_upd[u] for u in sorted(by_upd.keys())][-max_audits:]
    latest_name = os.path.basename(logs[-1]) if logs else None
    return latest_name, audits


def tail_text(path, max_bytes=4_000_000):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        raw = f.read()
    text = raw.decode("utf-8", errors="replace")
    if size > max_bytes and "\n" in text:
        text = text.split("\n", 1)[1]
    return text


def parse_audits(path, max_audits=40):
    audits = []
    cur = None
    for line in tail_text(path).splitlines():
        m = AUDIT_RE.search(line)
        if m:
            cur = {"upd": int(m.group(1)), "scenes": {}}
            audits.append(cur)
            continue
        if cur is None:
            continue
        if line[:1] not in (" ", ""):
            cur = None  # console line closes the block
            continue
        sm = SCENE_RE.match(line)
        if not sm:
            continue
        d = {
            "name": sm.group(1),
            "samp": float(sm.group(2)),
            "ema": float(sm.group(3)),
            "succ": float(sm.group(4)) if sm.group(4) else None,
            "dEMA": float(sm.group(5)) if sm.group(5) else None,
            "deliv": float(sm.group(6)),
            "eps": int(sm.group(7)),
        }
        for key, rx in FIELDS.items():
            mm = rx.search(line)
            if mm:
                d[key] = float(mm.group(1))
        cur["scenes"][d["name"]] = d
    return audits[-max_audits:]


_CACHE_LOCK = threading.Lock()
_CACHE = {}  # key -> (ts, raw_bytes, gz_bytes, last_mod)
_CACHE_TTL = 3.0


def _get_cached(key, builder):
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if entry is not None and (now - entry[0]) < _CACHE_TTL:
            return entry[1], entry[2], entry[3]
    raw, last_mod = builder()
    gz = gzip.compress(raw, compresslevel=4)
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic(), raw, gz, last_mod)
    return raw, gz, last_mod


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=MON, **kwargs)

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _accepts_gzip(self):
        return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

    def _send_bytes(self, raw, gz, content_type, last_mod=None):
        use_gz = self._accepts_gzip() and gz is not None
        body = gz if use_gz else raw
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        if last_mod is not None:
            self.send_header("Last-Modified", self.date_time_string(last_mod))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        gz = gzip.compress(data, compresslevel=4) if len(data) > 512 else None
        self._send_bytes(data, gz, "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/__shutdown":
            self._send_json({"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if path == "/metrics.jsonl":
            rdir = newest_run_dir()
            if not rdir:
                self.send_error(404, "no runs under runs/")
                return
            path_ = os.path.join(rdir, "metrics.jsonl")
            if not os.path.isfile(path_):
                self._send_bytes(b"", None, "application/json")
                return
            try:
                raw, gz, last_mod = _get_cached(
                    "metrics:" + rdir,
                    lambda: (load_stitched_metrics(path_), os.path.getmtime(path_)),
                )
            except OSError as exc:
                self.send_error(500, str(exc))
                return
            self._send_bytes(raw, gz, "application/json", last_mod=last_mod)
            return
        if path == "/archives.json":
            arch_dir = os.path.join(MON, "archive")
            items = []
            if os.path.isdir(arch_dir):
                for fp in sorted(glob.glob(os.path.join(arch_dir, "*.html")), key=os.path.getmtime, reverse=True):
                    base = os.path.basename(fp)
                    aid = base[:-5]
                    label = aid
                    meta_p = os.path.join(arch_dir, f"{aid}_meta.json")
                    if os.path.isfile(meta_p):
                        try:
                            meta = json.load(open(meta_p, "r", encoding="utf-8"))
                            label = str(meta.get("label") or label)
                        except Exception:
                            pass
                    items.append({"id": aid, "label": label, "href": f"archive/{base}", "mtime": int(os.path.getmtime(fp))})
            self._send_json({"archives": items})
            return
        if path.startswith("/archive/") and (path.endswith(".jsonl") or path.endswith(".json")):
            arch_root = os.path.realpath(os.path.join(MON, "archive"))
            rel = path[len("/archive/"):]
            target = os.path.realpath(os.path.join(arch_root, rel))
            if not target.startswith(arch_root + os.sep) or not os.path.isfile(target):
                self.send_error(404, "archive not found")
                return
            try:
                raw, gz, last_mod = _get_cached(
                    "arch:" + rel,
                    lambda: (open(target, "rb").read(), os.path.getmtime(target)),
                )
            except OSError as exc:
                self.send_error(500, str(exc))
                return
            ctype = "application/json; charset=utf-8" if path.endswith(".json") else "application/json"
            self._send_bytes(raw, gz, ctype, last_mod=last_mod)
            return
        if path == "/scene_audit.json":
            rdir = newest_run_dir()
            mpath = os.path.join(rdir, "metrics.jsonl") if rdir else None
            try:
                def _build_sa():
                    log_name, audits = stitched_audits(mpath, active_run_dir=rdir)
                    run_name = os.path.basename(rdir) if rdir else None
                    booting = bool(rdir and not os.path.isfile(mpath))
                    payload = {
                        "run": run_name,
                        "log": log_name,
                        "booting": booting,
                        "audits": audits,
                        "total_steps": read_total_steps(mpath) if rdir else None,
                    }
                    return json.dumps(payload, ensure_ascii=False).encode("utf-8"), None

                raw, gz, _ = _get_cached("scene_audit:" + (rdir or ""), _build_sa)
            except OSError as exc:
                self.send_error(500, str(exc))
                return
            self._send_bytes(raw, gz, "application/json; charset=utf-8")
            return
        super().do_GET()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8088
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler) as srv:
        print(f"serving {MON} on http://127.0.0.1:{port}", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
