"""Scripted stand-ins so the whole pipeline can be tested without network, API keys or audio models."""
import json

import numpy as np


class FakeLLM:
    """Replies by matching a substring of the prompt's QUESTION line. Records every call."""
    provider, model = "fake", "fake"
    configured = True

    def __init__(self, script=None, default=None):
        self.script = script or []        # [(substring_of_question, reply_str_or_callable)]
        self.default = default
        self.calls = []
        self.insight = None

    def describe(self):
        return "fake:fake"

    def complete(self, system, user, *, max_tokens=900, temperature=0.0, timeout=None):
        self.calls.append({"system": system, "user": user})
        if "ONE short spoken sentence" in system:
            if self.insight is None:
                raise RuntimeError("no insight")
            return self.insight
        q = user.split("QUESTION:")[-1].strip().lower()
        fail = "YOUR PREVIOUS ATTEMPT FAILED" in user
        for key, reply in sorted(self.script, key=lambda kr: -len(kr[0])):
            if key.lower() in q:
                r = reply(user, fail) if callable(reply) else reply
                if r is not None:
                    return r
        if self.default is not None:
            return self.default(user) if callable(self.default) else self.default
        return json.dumps({"action": "refuse", "reason": "I can't answer that from this data."})


def sql_reply(sql, title="", chart="", assumptions=None):
    return json.dumps({"action": "sql", "sql": sql, "title": title, "chart": chart, "assumptions": assumptions or []})


class FakeTTS:
    available = True

    def __init__(self):
        self.spoken = []

    def synth(self, text):
        self.spoken.append(text)
        return np.zeros(2400, dtype=np.int16), 24000, 5.0
