"""Time-based checkpointing with retention: a checkpoint every `minutes`, the
newest `keep_recent` kept, and older ones thinned to the newest per calendar day."""
import datetime
import os
import pickle

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600


def checkpoints_to_delete(saved, keep_recent):
    """saved: [(path, datetime)] oldest first.  Returns the paths to delete:
    all but the newest keep_recent, except the newest of each day among them."""
    older = saved[:-keep_recent] if keep_recent else saved
    newest_per_day = {}
    for path, when in older:
        newest_per_day[when.date()] = path
    keep = set(newest_per_day.values())
    return [path for path, _ in older if path not in keep]


class Checkpointer:
    def __init__(self, base_path, start_time, minutes, keep_recent):
        self.base_path = base_path
        self.start_time = start_time
        self.seconds = minutes * SECONDS_PER_MINUTE
        self.keep_recent = keep_recent
        self.saved = []  # this run's checkpoints, oldest first
        self.last = datetime.datetime.now().astimezone()

    def due(self, final=False):
        return final or (datetime.datetime.now().astimezone() - self.last).total_seconds() >= self.seconds

    def save(self, iteration, dic):
        """Writes the checkpoint, prunes this run's older ones; returns its path."""
        path = f"{self.base_path}_{self.start_time}_{iteration:05d}.pkl"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(dic, f)
        self.last = datetime.datetime.now().astimezone()
        self.saved = [s for s in self.saved if s[0] != path] + [(path, self.last)]
        for old in checkpoints_to_delete(self.saved, self.keep_recent):
            os.remove(old)
        self.saved = [s for s in self.saved if os.path.exists(s[0])]
        return path
