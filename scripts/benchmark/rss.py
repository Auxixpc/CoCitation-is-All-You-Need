"""Measure the Windows process working set over one inference interval."""
import os
from threading import Event, Thread


class InferenceMemory:
    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("This stage-specific working-set probe requires Windows")
        from scripts.memory_win import memory
        self.memory = memory
        self.done = Event()
        self.samples = 0
        self.peak = 0

    def sample(self):
        while not self.done.wait(0.01):
            self.peak = max(self.peak, self.memory()["rss"])
            self.samples += 1

    def start(self):
        self.before = self.memory()
        self.worker = Thread(target=self.sample, daemon=True)
        self.worker.start()

    def finish(self):
        after = self.memory()
        self.done.set()
        self.worker.join()
        self.peak = max(self.peak, self.before["rss"], after["rss"])
        if after["peak_rss"] > self.before["peak_rss"]:
            self.peak = max(self.peak, after["peak_rss"])
        return dict(test_peak_rss_mib=self.peak / 2**20, rss_samples=self.samples,
                    rss_sampling_interval_ms=10)
