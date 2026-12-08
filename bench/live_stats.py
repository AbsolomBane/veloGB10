#!/usr/bin/env python3
# Live terminal monitor for a veloGB10 EXL3 server (written on an ASUS GX10 / GB10).
#
# Sources:
#  * an OpenAI proxy's /metrics on --url as a fallback for request counters,
#  * the engine's native /metrics on --native (v0.7.3+): decode, prefill, KV positions, shared KV pool,
#  * the engine log (--log, default: newest ~/logs/velo-*.log): last request, MTP acceptance,
#  * nvidia-smi: GPU utilization, power, SM clock, temperature; /proc/meminfo: memory.
#
# The KV POOL capacity in tokens is estimated for Ruby q8. SSD spill occupancy comes from local snapshot files.
# Usage:  ./live_stats.py [--url http://127.0.0.1:18300] [--native http://127.0.0.1:18301] [--interval 1.0] [--log FILE] [--once]
# Exit:   Ctrl+C
import argparse, glob, os, re, shutil, subprocess, sys, time, urllib.request
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:18300")
ap.add_argument("--interval", type=float, default=1.0)
ap.add_argument("--log", default="")
ap.add_argument("--native", default="http://127.0.0.1:18301", help="native veloGB10 /metrics (v0.7.3+)")
ap.add_argument("--once", action="store_true", help="one reading, then exit")
A = ap.parse_args()
BASE = A.url.rstrip("/")
ESC = "\033" if sys.stdout.isatty() else ""
c = lambda code, s: s if not ESC else f"{ESC}[{code}m{s}{ESC}[0m"
dim = lambda s: c("2", s); bold = lambda s: c("1", s); grn = lambda s: c("32", s)
yel = lambda s: c("33", s); red = lambda s: c("31", s); cya = lambda s: c("36", s)


def scrape():
    try:
        t = urllib.request.urlopen(BASE + "/metrics", timeout=3).read().decode()
        return {l.split()[0]: float(l.split()[1]) for l in t.splitlines() if l and l[0] != "#" and len(l.split()) == 2}
    except Exception:
        return None


_steps = deque(maxlen=60)   # (t, scheduler_steps_total, requests_running) from native /metrics v0.7.3+
_arm = deque(maxlen=60)    # (t, arm_tok_total, arm_ms_total) v0.7.5
_ctx = {}
_kv = deque(maxlen=60)     # (monotonic time, used KV rows, decode tokens, running requests, restore hits)
_lanes = deque(maxlen=60)  # (monotonic time, {lane: active positions}): per-lane decode / prefill
_th = deque(maxlen=120)    # (monotonic time, paced s, holds, hottest zone C, guard on): engine thermal guard
_spec = deque(maxlen=900)  # (monotonic time, draft, accepted, emitted, rounds): these move when a request finishes


def lane_rates(window):
    """Per lane over the last `window` s -> (span, {lane: decode tok/s}, {lane: prefill tok/s}).
    A small step on a running lane is decode; a large jump is a prefill chunk. A lane that just
    started (0 -> N) mixes cache restore with prefill, so it is not counted."""
    now = time.monotonic(); r = [x for x in _lanes if now - x[0] <= window]
    dec, pf = {}, {}
    if len(r) < 2 or r[-1][0] - r[0][0] < min(2.0, window / 2): return None, dec, pf
    span = r[-1][0] - r[0][0]
    for (t0, p0), (t1, p1) in zip(r, r[1:]):
        dt = t1 - t0
        for lane, v in p1.items():
            a = p0.get(lane, 0)
            if a <= 0 or v <= a: continue
            if v - a <= 250 * dt: dec[lane] = dec.get(lane, 0) + v - a
            else: pf[lane] = pf.get(lane, 0) + v - a
    return span, {k: x / span for k, x in dec.items()}, {k: x / span for k, x in pf.items()}


def first_last(q, window):
    """First and last sample inside the window, or None."""
    now = time.monotonic(); r = [x for x in q if now - x[0] <= window]
    return (r[0], r[-1]) if len(r) >= 2 else None
_pf = {}                   # last request: real prefill = (prompt - cached) / TTFT
def prefill_live(window=12.0):
    """Estimate wall-clock prefill speed from completed chunks within a stable window."""
    now = time.monotonic()
    samples = [sample for sample in _kv if now - sample[0] <= window]
    tokens = elapsed = 0.0
    for prev, curr in zip(samples, samples[1:]):
        dt = curr[0] - prev[0]
        decoded = curr[2] - prev[2]
        new_rows = curr[1] - prev[1] - decoded
        if dt <= 0 or curr[3] <= 0 or prev[3:] != curr[3:] or decoded < 0 or not (0 <= new_rows <= 8000 * dt):
            tokens = elapsed = 0.0
            continue
        # KV positions update at chunk boundaries. Count the time between jumps, too.
        tokens += new_rows
        elapsed += dt
    return tokens / elapsed if elapsed >= window / 2 and tokens > 64 else None
def decode_arm(window=15.0):
    """(tok/s over the last seconds, cumulative tok/s) from the time actually spent decoding."""
    now = time.time(); r = [x for x in _arm if now - x[0] <= window]
    live = None
    if len(r) >= 2 and r[-1][2] > r[0][2]: live = (r[-1][1] - r[0][1]) / (r[-1][2] - r[0][2]) * 1000
    elif len(r) >= 2: live = 0.0
    cum = _arm[-1][1] / _arm[-1][2] * 1000 if _arm and _arm[-1][2] else None
    return live, cum


def native():
    """v0.7.3+: token counters update only at the end, but scheduler_steps_total is live."""
    _ctx["running"] = None
    try:
        t = urllib.request.urlopen(A.native + "/metrics", timeout=2).read().decode()
        d = {l.split()[0]: float(l.split()[1]) for l in t.splitlines() if l.startswith("velogb10_") and len(l.split()) == 2}
        _steps.append((time.time(), d["velogb10_scheduler_steps_total"], d.get("velogb10_requests_running", 0)))
    except Exception:
        pass
    # v0.7.5+: no [spec-pass]/[mtp-stats] in the log; the spec_lanes arm_tok/arm_ms counters are live = pure decode
    try:
        tok = sum(float(l.split()[1]) for l in t.splitlines() if l.startswith("velogb10_spec_lanes_arm_tok_total"))
        ms = sum(float(l.split()[1]) for l in t.splitlines() if l.startswith("velogb10_spec_lanes_arm_ms_total"))
        g = lambda k: next((float(l.split()[1]) for l in t.splitlines() if l.startswith(k + " ")), 0.0)
        _arm.append((time.time(), tok, ms))
        lanes = []
        for key, capacity in d.items():
            if lane := re.fullmatch(r'velogb10_kv_lane_positions_capacity\{lane="(\d+)"\}', key):
                labels = key[key.index("{"):]
                active = d.get("velogb10_kv_lane_positions_used" + labels, 0)
                dormant = d.get("velogb10_kv_lane_positions_cached" + labels, 0)
                lanes.append((int(lane[1]), active, dormant, capacity))
        _lanes.append((time.monotonic(), {l: a for l, a, _, _ in lanes}))
        _th.append((time.monotonic(), g("velogb10_thermal_paced_seconds_total"), g("velogb10_thermal_holds_total"),
                    d.get('velogb10_thermal_celsius{which="now"}'), d.get("velogb10_thermal_guard", 0)))
        _spec.append((time.monotonic(), g("velogb10_spec_draft_tokens_total"), g("velogb10_spec_accepted_tokens_total"),
                      g("velogb10_spec_emitted_tokens_total"), g("velogb10_spec_rounds_total")))
        lane_used, lane_cap = max(((active, capacity) for _, active, _, capacity in lanes), default=(0, 0))
        _ctx.update(used=g("velogb10_kv_positions_used"), lane_used=lane_used, lane_cap=lane_cap,
                    running=d.get("velogb10_requests_running"), lanes=sorted(lanes),
                    finished=sum(value for key, value in d.items() if key.startswith("velogb10_requests_total{")),
                    generated=g("velogb10_generation_tokens_total"),
                    prompt=g("velogb10_prompt_tokens_total"), cached=g("velogb10_prompt_tokens_cached_total"),
                    cached_positions=g("velogb10_kv_positions_cached"), pool_mode=d.get("velogb10_kv_vmm_mode"),
                    pool_bytes=g("velogb10_kv_vmm_pool_bytes"), pool_mapped=g("velogb10_kv_vmm_mapped_bytes"))
        restore_hits = g("velogb10_prefix_pool_hits_total") + g("velogb10_kv_spill_hits_total")
        _kv.append((time.monotonic(), _ctx["used"], tok, g("velogb10_requests_running"), restore_hits))
        tc, ts = g("velogb10_time_to_first_token_seconds_count"), g("velogb10_time_to_first_token_seconds_sum")
        u = (tc, ts, _ctx["prompt"], _ctx["cached"])
        if _pf.get("u") and tc > _pf["u"][0]:   # a new request reached its first token
            dt = ts - _pf["u"][1]; new = (_ctx["prompt"] - _pf["u"][2]) - (_ctx["cached"] - _pf["u"][3])
            _pf["last"] = (new / dt if dt > 0 else 0.0, new, _ctx["cached"] - _pf["u"][3], dt, time.time())
        _pf["u"] = u
    except Exception:
        pass


def plain_live(rps, window=15.0):
    """Plain steps without MTP (many streams): each step yields one token per active stream. Estimate (also counts prefill steps)."""
    now = time.time(); r = [x for x in _steps if now - x[0] <= window]
    if len(r) < 2 or r[-1][0] == r[0][0]: return None, 0.0
    sps = (r[-1][1] - r[0][1]) / (r[-1][0] - r[0][0]); run = sum(x[2] for x in r) / len(r)
    return max(0.0, sps - (rps or 0.0)) * run, sps


def logfile():
    if A.log: return A.log
    fs = [f for f in glob.glob(os.path.expanduser("~/logs/velo-*.log")) if "proxy" not in f and "paza" not in f]
    return max(fs, key=os.path.getmtime) if fs else None


class EngineLog:
    """Reads only the new lines of the engine log."""
    RE_TIMESTAMP = re.compile(r"^(\[[^\]]+\]) \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ")
    RE_SPEC = re.compile(r"^\[spec-pass\] rounds (\d+)")
    RE_STREAM = re.compile(r"^\[req\] stream\s+prompt_tokens=(\d+)")
    RE_MTP = re.compile(r"^\[mtp-stats\].*?gen=(\d+).*?accepted=\d+ \(([\d.]+)%\) tok/round=([\d.]+) ms/round=([\d.]+)")
    RE_DONE = re.compile(r"^\[req\] done\s+tok=(\d+) \(([\d.]+) tok/s wall\) finish=(\S+)")

    def __init__(self):
        self.path = None; self.pos = 0
        self.rounds_hist = deque(maxlen=120)        # (t, rounds)
        self.prompt = None; self.t_start = None
        self.mtp = None; self.done = None; self.history = deque(maxlen=60)
        self.tok_per_round = 3.0

    def read_new(self):
        p = logfile()
        if p != self.path:
            self.path, self.pos = p, (max(0, os.path.getsize(p) - 60000) if p else 0)  # priming: the last finished request
        if not p: return
        if os.path.getsize(p) < self.pos: self.pos = 0
        with open(p, errors="replace") as f:
            f.seek(self.pos); linii = f.readlines(); self.pos = f.tell()
        now = time.time(); amorsare = not getattr(self, "amorsat", False); self.amorsat = True
        for l in linii:
            l = self.RE_TIMESTAMP.sub(r"\1 ", l, count=1)
            if m := self.RE_SPEC.match(l):
                if not amorsare: self.rounds_hist.append((now, int(m[1])))
            elif m := self.RE_STREAM.match(l): self.prompt, self.t_start = int(m[1]), (None if amorsare else now)
            elif m := self.RE_MTP.match(l):
                self.mtp = (int(m[1]), float(m[2]), float(m[3]), float(m[4])); self.tok_per_round = float(m[3])
            elif m := self.RE_DONE.match(l):
                self.done = (int(m[1]), float(m[2]), m[3], None if amorsare else now)
                if not amorsare: self.history.append((now, int(m[1]), float(m[2])))

    def decode_live(self, window=15.0):
        """rounds/s over the last seconds x tokens/round (last known value)."""
        now = time.time()
        r = [x for x in self.rounds_hist if now - x[0] <= window]
        if len(r) < 2 or r[-1][0] == r[0][0]: return None
        rps = (r[-1][1] - r[0][1]) / (r[-1][0] - r[0][0])
        return rps * self.tok_per_round if rps > 0 else 0.0

    def rps(self, window=15.0):
        now = time.time(); r = [x for x in self.rounds_hist if now - x[0] <= window]
        if len(r) < 2 or r[-1][0] == r[0][0]: return 0.0
        return max(0.0, (r[-1][1] - r[0][1]) / (r[-1][0] - r[0][0]))


def meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, _, rest = line.partition(":"); d[k] = int(rest.split()[0]) // 1024
    return d


_tc = {"t": 0.0, "v": (None, None, None)}
_gpu = {"util": None, "pw": None, "clk": None, "ist": []}
def temperatures():
    if time.time() - _tc["t"] < 2.0: return _tc["v"]
    g = s = n = None
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw,clocks.sm",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3).stdout.strip().split(",")
        o = [x.strip() for x in o]
        g = int(o[0]) if o and o[0].isdigit() else None
        f = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None   # GPU utilization / power / clock
        if len(o) >= 4:
            u = f(o[1]); _gpu.update(util=u, pw=f(o[2]), clk=f(o[3]))
            if u is not None: _gpu["ist"].append((time.time(), u)); _gpu["ist"] = [x for x in _gpu["ist"] if time.time() - x[0] <= 60]
    except Exception: pass
    try:
        z = [int(open(f).read()) / 1000 for f in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
        s = max(z) if z else None
        for h in glob.glob("/sys/class/hwmon/hwmon*"):
            if open(h + "/name").read().strip() == "nvme": n = int(open(h + "/temp1_input").read()) / 1000
    except Exception: pass
    _tc.update(t=time.time(), v=(g, s, n)); return _tc["v"]


def kv_pool():
    """Return active and cached positions against the estimated q8 KV pool capacity."""
    tokens_per_gb = 52_000  # Ruby q8: about 1.04M positions for a 20 GB pool.
    if _ctx.get("pool_mode") is not None:
        if _ctx["pool_mode"] != 2 or _ctx["pool_bytes"] <= 0:
            return None
        cap = _ctx["pool_bytes"] / 1e9 * tokens_per_gb
        return cap, _ctx["used"], _ctx["cached_positions"]
    try:
        pid = subprocess.run(["pgrep", "-f", "gb10_inference --server"], capture_output=True, text=True).stdout.split()[0]
        argv = open(f"/proc/{pid}/cmdline").read().split("\0")
        flag = lambda f: argv[argv.index(f) + 1] if f in argv and argv.index(f) + 1 < len(argv) else None
        if flag("--kv-pool") != "lazy" or not flag("--kv-pool-gb"): return None
        cap = float(flag("--kv-pool-gb")) * tokens_per_gb
        t = urllib.request.urlopen(A.native + "/metrics", timeout=2).read().decode()
        g = lambda k: int(float(re.search(r"^" + k + r" ([0-9.e+]+)", t, re.M).group(1)))
        act, cac = g("velogb10_kv_positions_used"), g("velogb10_kv_positions_cached")
        return cap, act, cac
    except Exception: return None


def bar(frac, w=22):
    frac = max(0.0, min(1.0, frac)); k = int(round(frac * w))
    return (red if frac >= 0.9 else grn)("█" * k) + dim("░" * (w - k))


def spill_usage():
    """Read the local head's completed spill files, without opening their payloads."""
    endpoint = urlsplit(A.native)
    if endpoint.hostname not in ("127.0.0.1", "localhost", "::1"):
        return None

    def option(args, flag, default=None):
        for index, arg in enumerate(args):
            if arg == flag:
                return args[index + 1] if index + 1 < len(args) else default
            if arg.startswith(flag + "="):
                return arg[len(flag) + 1:]
        return default

    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    pids = subprocess.run(["pgrep", "-x", "gb10_inference"], capture_output=True, text=True).stdout.split()
    for pid in pids:
        proc = Path("/proc") / pid
        try:
            args = (proc / "cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")
            if "--server" not in args or option(args, "--port", "8000") != str(port):
                continue
            spill = option(args, "--kv-spill", "off")
            limit = int(option(args, "--kv-spill-gb", "64")) << 30
            if spill == "off" or limit <= 0:
                return None
            directory = Path("/tmp/gb10_kv_spill" if spill == "auto" else spill)
            if not directory.is_absolute():
                directory = (proc / "cwd").resolve() / directory
            used = count = 0
            with os.scandir(directory) as snapshots:
                for snapshot in snapshots:
                    if not re.fullmatch(r"conv[0-9a-f]{16}_rank0\.ksp", snapshot.name):
                        continue
                    try:
                        if snapshot.is_file(follow_symlinks=False):
                            used += snapshot.stat(follow_symlinks=False).st_size
                            count += 1
                    except FileNotFoundError:
                        continue  # A restore or eviction can remove a snapshot during this scan.
            return used, limit, count
        except (OSError, ValueError):
            continue
    return None


_spill_sample = (float("-inf"), None)


def live_spill_usage():
    global _spill_sample
    now = time.monotonic()
    if now - _spill_sample[0] >= 5:
        _spill_sample = (now, spill_usage())
    return _spill_sample[1]


def cache_green(s):
    return c("38;2;0;110;55", s)


def kv_pool_bar(active, cached, capacity, width=22):
    scale = max(capacity, active + cached)
    if scale <= 0:
        return dim("░" * width)
    active_cells = round(width * active / scale)
    used_cells = round(width * (active + cached) / scale)
    return (grn("█" * active_cells) + cache_green("█" * (used_cells - active_cells)) +
            dim("░" * (width - used_cells)))


def render(m, j, peak):
    L = [bold("  veloGB10 · Flash-Next EXL3") + dim(f"   {BASE}   ") + dim(time.strftime("%H:%M:%S")),
         dim("  kv-pool fork by AbsolomBane · https://github.com/AbsolomBane/veloGB10"), ""]
    alive = subprocess.run(["pgrep", "-f", "gb10_inference --server"], capture_output=True).returncode == 0
    L.append("  ENGINE   " + (grn("running") if alive else red("STOPPED")) + dim(f"   log {os.path.basename(j.path or '-')}"))
    if (running := _ctx.get("running")) is not None:
        lanes = _ctx["lanes"]
        slots = f" / {len(lanes)}" if lanes else ""
        _, dec5, pf5 = lane_rates(5.0)
        busy = [l for l, a, _, _ in lanes if a > 0]
        nd = sum(1 for l in busy if l in dec5); npf = sum(1 for l in busy if l in pf5 and l not in dec5)
        # requests_running counts requests holding a lane; one that is still restoring its context has no positions yet
        states = (dim("   ·  ") + grn(f"decoding {nd}") + dim(" · ") + cya(f"prefill {npf}") + dim(" · ") +
                  yel(f"waiting {len(busy) - nd - npf}") +
                  (dim(" · ") + yel(f"starting {running - len(busy):.0f}") if running > len(busy) else "")) if running else ""
        L.append("  ACTIVE LANES " + bold(f"{running:.0f}{slots}") + states + dim(f"   finished {_ctx['finished']:,.0f}"))
        L.append(dim(f"           prompt total {_ctx['prompt']:,.0f}   generated total {_ctx['generated']:,.0f}"))
        for lane, active, dormant, capacity in lanes:
            if active:
                detail = grn(f"active context {active:,.0f}") + (
                    grn(f" · decode {dec5[lane]:.0f} tok/s") if lane in dec5 else
                    cya(" · prefill") if lane in pf5 else yel(" · waiting"))
            elif dormant:
                detail = cache_green(f"KV dormant {dormant:,.0f}")
            else:
                detail = dim("empty")
            L.append(f"    lane {lane:<2} {kv_pool_bar(active, dormant, capacity)}  {detail}" +
                     dim(f" / {capacity:,.0f}"))
        if spill := live_spill_usage():
            used, limit, count = spill
            L.append("")
            L.append(bold("  KV SPILL SSD") + "   " + bar(used / limit) +
                     f" {used / (1 << 30):.2f}/{limit / (1 << 30):.2f} GiB" +
                     dim(f"   {count} snapshot{'s' if count != 1 else ''}"))
    elif m is None:
        L.append("  " + red("the proxy does not answer /metrics (velo-proxy.py on :18300?)"))
    else:
        run = int(m.get("velo:num_requests_running", 0))
        L.append("  REQUESTS running (proxy) " + bold(str(run)) + dim(
                 f"   finished {int(m.get('velo:request_success_total', 0))}"))
        L.append(dim(f"           prompt total {int(m.get('velo:prompt_tokens_total', 0)):,}   generated total {int(m.get('velo:generation_tokens_total', 0)):,}"))
    L.append("")
    # Aggregate decode = sum of the small per-lane decode steps over 5 s. The spec_lanes arm counters give
    # one lane's rate (serial arm only), and generation/spec_* totals only move when a request finishes.
    dm = j.decode_live(); pl, sps = plain_live(j.rps())
    dl = (dm or 0.0) + (pl or 0.0) if (dm is not None or pl is not None) else None   # older engines with [spec-pass]
    span5, dec5, _ = lane_rates(5.0)
    if span5 is not None: dl, pl = sum(dec5.values()), None
    if dl is not None and dl > 0: peak[0] = max(peak[0], dl)
    L.append(bold("  DECODE LIVE") + dim("  (all lanes, sum of decode steps, 5 s window)"))
    per = f"   {dl / len(dec5):.1f} tok/s per decoding lane" if dl and dec5 else ""
    L.append("    now      " + ((grn if dl else yel)(f"{dl:7.1f} tok/s") if dl is not None else dim("      - tok/s")) +
             dim("   peak ") + grn(f"{peak[0]:.1f}") + dim(per))
    sp = first_last(_spec, 120.0)
    if sp:
        (_, d0, a0, e0, r0), (_, d1, a1, e1, r1) = sp
        if r1 > r0 and d1 > d0:
            L.append(dim(f"    MTP last 2 min: {(e1 - e0) / (r1 - r0):.2f} tok/round · acceptance {(a1 - a0) / (d1 - d0) * 100:.0f}%"))
        elif r1 > 0 and d1 > 0:
            L.append(dim(f"    MTP since boot: {e1 / r1:.2f} tok/round · acceptance {a1 / d1 * 100:.0f}%"))
    if "used" in _ctx:
        if _ctx["lane_cap"]:
            L.append(dim(f"    Largest lane {_ctx['lane_used']:,.0f} / {_ctx['lane_cap']:,.0f} tokens"))
        L.append(dim(f"    Active KV total {_ctx['used']:,.0f} tokens"))
        if pr := _ctx["prompt"]:
            L.append(dim(f"    Prompt cache {_ctx['cached'] / pr * 100:.0f}% of {pr:,.0f} tokens since boot"))
    pv = prefill_live()
    span12, _, pf12 = lane_rates(12.0)
    if span12 is not None: pv = sum(pf12.values())
    L.append(bold("  PREFILL") + dim("  (live: prefill chunks on running lanes, 12 s window)"))
    L.append("    live est " + (cya(f"{pv:7.0f} tok/s") if pv else dim("      - tok/s")))
    if _pf.get("last"):
        v, new, hit, dt, t = _pf["last"]
        L.append(f"    last     {v:,.0f} tok/s" + dim(f"   {new:,.0f} new + {hit:,.0f} from cache · TTFT {dt:.1f} s · {time.time() - t:.0f} s ago"))
    if pl:
        L.append(dim(f"    of which MTP {dm or 0:.1f} + plain steps without MTP ~{pl:.1f} (engine steps {sps:.1f}/s; estimate, includes prefill)"))
    if j.prompt and j.t_start:
        L.append(dim(f"    current request: prompt {j.prompt:,} tokens, for {time.time() - j.t_start:.0f} s"))
    L.append("")
    L.append(bold("  LAST REQUEST") + dim("  (from the log, at finish)"))
    if j.mtp:
        gen, acc, tr, ms = j.mtp
        L.append(f"    pure decode {grn(f'{tr / ms * 1000:.1f} tok/s')}" + dim(f"   MTP acceptance ") + f"{acc:.1f}%" +
                 dim(f"   {tr:.2f} tok/round · {ms:.1f} ms/round · {gen} tokens"))
    if j.done:
        tok, wall, fin, t = j.done
        when = f"{time.time() - t:.0f} s ago" if t else "before the monitor started"
        L.append(f"    per request {wall:.1f} tok/s" + dim(f" (with prefill)   {tok} tokens · {fin} · {when}"))
    if j.history:
        rec = [x for x in j.history if time.time() - x[0] <= 600]
        if rec:
            tok = sum(x[1] for x in rec)
            L.append(dim(f"    last 10 min: {len(rec)} requests, {tok:,} tokens, average {sum(x[2] for x in rec) / len(rec):.1f} tok/s per request"))
    if not (j.mtp or j.done): L.append(dim("    no request finished yet"))
    L.append("")
    mem = meminfo(); tot, av, fr = mem["MemTotal"], mem["MemAvailable"], mem["MemFree"]
    sw = mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)
    L.append(bold("  MEMORY") + "    " + bar((tot - av) / tot) + f" {(tot - av) / 1024:6.1f}/{tot / 1024:.1f} GiB used")
    L.append("    available " + (red if av < 4096 else grn)(f"{av / 1024:6.2f} GiB") + dim(f"   free {fr / 1024:.2f} GiB") +
             (dim(f"   swap {sw / 1024:.2f} GiB") if sw else ""))
    temperatures()
    u = _gpu["util"]
    if u is not None:
        med = sum(x[1] for x in _gpu["ist"]) / len(_gpu["ist"]) if _gpu["ist"] else u
        L.append(bold("  GPU") + "       " + bar(u / 100) + f" {u:3.0f}%" + dim(f"   60 s avg {med:.0f}%") +
                 (dim(f"   {_gpu['pw']:.1f} W") if _gpu["pw"] is not None else "") +
                 (dim(f"   SM {_gpu['clk']:.0f} MHz") if _gpu["clk"] is not None else ""))
    bz = kv_pool()
    if bz:
        if u is not None:
            L.append("")
        cap, act, cac = bz
        used = act + cac
        usage = f" {used / 1e6:.2f}/{cap / 1e6:.2f}M tokens (est. cap)"
        L.append(bold("  KV POOL") + "   " + kv_pool_bar(act, cac, cap) + usage)
        mp, pb = _ctx.get("pool_mapped") or 0, _ctx.get("pool_bytes") or 0
        L.append("           " + grn(f"active {act:,.0f}") + " + " + cache_green(f"cache {cac:,.0f}") +
                 (dim(f"   mapped {mp / 2**30:.1f} / {pb / 2**30:.1f} GiB") if pb else ""))
    pz = os.path.expanduser("~/logs/velo-guard.log")
    if os.path.exists(pz) and os.path.getsize(pz):
        L.append("    " + red("memory guard stepped in: ") + open(pz).read().strip().splitlines()[-1])
    g, s, n = temperatures()
    t = lambda v, p: dim("-") if v is None else (red if v >= p else grn)(f"{v:.0f} °C")
    L.append("")
    L.append(bold("  TEMP") + "   GPU " + t(g, 85) + dim("   SoC/CPU ") + t(s, 85) + dim("   NVMe ") + t(n, 70) + dim("   (every 2 s)"))
    th = first_last(_th, 30.0)
    if th and th[1][4]:   # --thermal-guard: the engine paces GPU work from the soft limit and holds at the hard one
        (t0, p0, h0, _, _), (t1, p1, h1, tv, _) = th
        frac = (p1 - p0) / (t1 - t0) if t1 > t0 else 0.0
        L.append("    engine thermal guard " + (t(tv, 85) if tv is not None else dim("-")) + dim(" (hottest zone)") +
                 "   paced " + (red if frac > 0.05 else yel if frac > 0 else grn)(f"{frac * 100:.0f}%") + dim(" of last 30 s") +
                 "   holds " + (red if h1 > h0 else grn)(f"+{h1 - h0:.0f}") + dim(f"   (total {h1:.0f})"))
    L.append(dim("  Ctrl+C to exit"))
    return L


def main():
    j = EngineLog(); peak = [0.0]
    if A.once:
        j.read_new(); native(); time.sleep(A.interval); j.read_new(); native(); print("\n".join(render(scrape(), j, peak))); return
    try:
        while True:
            j.read_new(); native()
            lines = render(scrape(), j, peak)
            w = shutil.get_terminal_size((100, 30)).columns
            sys.stdout.write("\033[H\033[2J" + "\n".join(l[: w + 40] for l in lines) + "\n"); sys.stdout.flush()
            time.sleep(A.interval)
    except KeyboardInterrupt:
        print()

main()
