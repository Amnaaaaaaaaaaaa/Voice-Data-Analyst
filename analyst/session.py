"""Per-browser-connection conversation state: previous query (for follow-ups) and any open clarification."""
from dataclasses import dataclass, field


@dataclass
class Pending:
    kind: str                    # vague_rank | vague_time | ambiguous_value | source | llm
    question: str                # what we asked out loud
    options: list
    original: str                # the question being clarified (corrected text)
    source_id: str | None = None
    rounds: int = 1
    source_options: dict = field(default_factory=dict)   # option label -> source id


@dataclass
class Session:
    id: str
    previous: dict | None = None      # {"question","sql","source_id","title"}
    pending: Pending | None = None
    history: list = field(default_factory=list)

    def reset(self):
        self.previous, self.pending = None, None
