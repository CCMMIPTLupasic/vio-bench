"""Detect loss of frame, IMU or output progress in monotonic host time."""

from threading import Lock

from .input import StreamFault, _ns


class Watchdog:
    def __init__(
        self,
        start_ns,
        *,
        imu_timeout_ns,
        frame_timeout_ns,
        output_timeout_ns,
        startup_timeout_ns,
    ):
        self._lock = Lock()
        self._now = _ns(start_ns)
        self._limits = {
            "imu": _ns(imu_timeout_ns),
            "frame": _ns(frame_timeout_ns),
            "pose": _ns(output_timeout_ns),
        }
        self._first = _ns(startup_timeout_ns)
        if min(self._first, *self._limits.values()) <= 0:
            raise ValueError("Positive stream deadlines required")
        self._last = dict.fromkeys(self._limits, self._now)
        self._ready = False
        self._fault = None

    def poll(self, now_ns, event=None):
        """Call on each arrival and from a periodic timer independent of inference."""
        now = _ns(now_ns)
        with self._lock:
            if self._fault:
                raise StreamFault(self._fault)
            if event is not None and event not in self._limits:
                raise ValueError("Unknown event")
            if now < self._now:
                self._fault = "Host clock moved backwards"
            for key, limit in self._limits.items():
                if key == "pose" and not self._ready:
                    limit = self._first
                if now - self._last[key] > limit:
                    self._fault = f"{key} deadline missed"
                    break
            if self._fault:
                raise StreamFault(self._fault)
            self._now = now
            if event is not None:
                self._last[event] = now
                self._ready |= event == "pose"
            return "receiving" if self._ready else "starting"
