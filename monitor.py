"""V2: keeps track of blocks as log lines arrive (no screen code here)."""
import re
from datetime import datetime

BLOCK = re.compile(r"blk_-?\d+")
WAIT = 600  # seconds of silence before the early check


class Monitor:
    def __init__(self, ids, to_event, score_live, score_final):
        self.ids = ids  # blocks we are watching
        self.to_event = to_event
        self.score_live = score_live
        self.score_final = score_final
        self.events, self.last, self.checked = {}, {}, set()
        self.alerts, self.finals = [], []
        self.lines, self.now, self.done = 0, None, False

    def early_check(self, block):
        if block in self.checked:
            return
        self.checked.add(block)
        score, alert = self.score_live(self.events[block])
        if alert:
            self.alerts.append({"log time": str(self.now), "block": block,
                                "score": round(score, 4),
                                "events": len(self.events[block])})

    def add(self, line):
        self.lines += 1
        self.now = datetime.strptime(line[:13], "%y%m%d %H%M%S")
        event = self.to_event(line.split(": ", 1)[-1].strip())
        for block in dict.fromkeys(BLOCK.findall(line)):
            if block not in self.ids:
                continue
            if block in self.last and self.quiet(block):
                self.early_check(block)  # before adding the late line
            self.events.setdefault(block, []).append(event)
            self.last[block] = self.now

    def quiet(self, block):
        return (self.now - self.last[block]).total_seconds() > WAIT

    def check_quiet(self):
        for block in self.events:
            if block not in self.checked and self.quiet(block):
                self.early_check(block)

    def finish(self):
        for block, events in self.events.items():
            self.early_check(block)
            score, alert = self.score_final(events)
            if alert:
                self.finals.append({"block": block, "score": round(score, 4),
                                    "events": len(events)})
        self.done = True
