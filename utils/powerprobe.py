"""Board power sampler for Jetson (INA3221 via hwmon, readable without root).

    pp = PowerProbe()                 # starts a 20 ms sampling thread (POWER_MS)
    idle = pp.idle(30)                # mean board power over 30 s with nothing running
    with pp.window("serve") as w: ... # w.result: energy_j, mean_w, peak_w, sec, n, temps
Channels: VDD_IN (board input; the number reported as 'power'), VDD_CPU_GPU_CV, VDD_SOC.
Energy is the trapezoidal integral of the samples inside the window (perf_counter clock).
"""
import glob
import os
import threading
import time


def _hwmon():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(os.path.join(h, "name")).read().strip() == "ina3221":
                return h
        except OSError:
            pass
    return None


def temps_c():
    out = {}
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            out[open(os.path.join(z, "type")).read().strip()] = int(open(os.path.join(z, "temp")).read()) / 1000
        except Exception:     # some zones are unreadable or return garbage; skip them
            pass
    return out


class PowerProbe:
    def __init__(self, sample_ms=None):
        self.h = _hwmon()
        self.dt = (sample_ms or float(os.environ.get("POWER_MS", "20"))) / 1000
        self.ch = {}
        if self.h:
            for i in (1, 2, 3):
                try:
                    lab = open(os.path.join(self.h, f"in{i}_label")).read().strip()
                    self.ch[lab] = (open(os.path.join(self.h, f"in{i}_input")), open(os.path.join(self.h, f"curr{i}_input")))
                except OSError:
                    pass
        self.samples = []            # (t, {label: watts})
        self._lock = threading.Lock()
        if self.ch:
            threading.Thread(target=self._loop, daemon=True).start()

    def _read(self):
        p = {}
        for lab, (fv, fi) in self.ch.items():
            fv.seek(0); fi.seek(0)
            p[lab] = int(fv.read()) * int(fi.read()) / 1e6      # mV * mA -> W
        return p

    def _loop(self):
        while True:
            s = (time.perf_counter(), self._read())
            with self._lock:
                self.samples.append(s)
                if len(self.samples) > 2_000_000:
                    del self.samples[:1_000_000]
            time.sleep(self.dt)

    def _between(self, t0, t1):
        with self._lock:
            return [s for s in self.samples if t0 <= s[0] <= t1]

    def stats(self, t0, t1, label="VDD_IN", idle_w=None):
        xs = self._between(t0, t1)
        if len(xs) < 2:
            return {"n": len(xs)}
        e = sum((b[0] - a[0]) * (a[1][label] + b[1][label]) / 2 for a, b in zip(xs, xs[1:]))
        sec = xs[-1][0] - xs[0][0]
        r = {"sec": round(t1 - t0, 3), "n": len(xs), "energy_j": round(e, 3), "mean_w": round(e / sec, 3),
             "peak_w": round(max(s[1][label] for s in xs), 3),
             "rail_mean_w": {k: round(sum(s[1][k] for s in xs) / len(xs), 3) for k in xs[0][1]}}
        if idle_w is not None:
            r["energy_above_idle_j"] = round(e - idle_w * sec, 3)
        return r

    def idle(self, seconds=30):
        t0 = time.perf_counter(); time.sleep(seconds)
        r = self.stats(t0, time.perf_counter())
        self.idle_w = r.get("mean_w")
        return r

    class _Win:
        def __init__(self, pp, name):
            self.pp, self.name, self.result = pp, name, None

        def __enter__(self):
            self.t_before = temps_c(); self.t0 = time.perf_counter(); return self

        def __exit__(self, *a):
            t1 = time.perf_counter(); time.sleep(2 * self.pp.dt)
            self.result = self.pp.stats(self.t0, t1, idle_w=getattr(self.pp, "idle_w", None))
            self.result.update(name=self.name, temp_start=self.t_before, temp_end=temps_c())
            return False

    def window(self, name):
        return PowerProbe._Win(self, name)
