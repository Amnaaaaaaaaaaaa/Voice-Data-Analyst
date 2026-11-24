"""When to ask the person a spoken question instead of guessing. Cheap rules run before the model is called."""
import re
from dataclasses import dataclass

from .schema_select import words

RANK = re.compile(r"\b(best|top|worst|bottom|biggest|largest|smallest|greatest|leading|most popular|least popular|most important|top performing|best performing|worst performing|key|main|major)\b", re.I)
MEASURE = re.compile(r"\b(revenue|sales|income|profit|spend|spent|cost|price|amount|value|payment|freight|shipping|orders?|purchases?|count|number|"
                     r"average|avg|mean|median|rating|ratings|score|scores|reviews?|quantity|volume|units|items?|sold|delivery|delivered|late|days|"
                     r"weight|size|how many|total|per|frequency|often|spending|expensive|cheap|cheapest|"
                     r"tracks?|albums?|invoices?|employees?|salary|stock|margin|growth)\b", re.I)
VAGUE_TIME = re.compile(r"\b(recently|lately|these days|nowadays|a while|the other day|not long ago|in the past|a few (?:months|weeks|days|years) ago|some time ago|currently)\b", re.I)
HAS_TIME = re.compile(r"\b(\d{4}|january|february|march|april|may|june|july|august|september|october|november|december|last (?:month|year|quarter|week|\d+ \w+)|"
                      r"this (?:month|year|quarter|week)|past \d+|previous|yesterday|today|since|between|q[1-4]|\d+ (?:days|weeks|months|years))\b", re.I)
ENTITY = re.compile(r"\b(customers?|clients?|buyers?|products?|items?|sellers?|vendors?|categories|category|cities|city|states?|countries|artists?|albums?|tracks?|"
                    r"employees?|suppliers?|stores?|regions?|genres?|orders?)\b", re.I)


@dataclass
class Clarification:
    kind: str
    question: str
    options: list


def measure_options(profile, selection=None) -> list:
    """Offer only measures that really exist somewhere in the connected data."""
    tabs = list(profile.tables.values())
    names = " ".join(c.name.lower() for t in tabs for c in t.columns)
    tnames = " ".join(t.name.lower() for t in tabs)
    opts = []
    if re.search(r"price|payment_value|amount|total|unitprice|revenue|sales", names):
        opts.append("total revenue")
    if re.search(r"order|invoice|purchase", tnames):
        opts.append("number of orders")
    if re.search(r"score|rating|stars", names):
        opts.append("average review score")
    if len(opts) < 2:
        opts += ["number of records"]
    return opts[:3]


def pre_checks(question: str, profile, hits: list, previous_exists: bool, is_followup: bool) -> Clarification | None:
    q = question.strip()
    if is_followup:
        return None
    for h in hits:
        if h.kind == "fuzzy" and h.ambiguous and h.alternatives:
            names = [h.value] + [a for a in h.alternatives[:2]]
            return Clarification("ambiguous_value", f"I heard '{h.span}'. Did you mean {', or '.join(names)}?", names)
    if VAGUE_TIME.search(q) and not HAS_TIME.search(q):
        return Clarification("vague_time", "What time period do you mean?", ["the last 30 days", "last quarter", "last year", "all time"])
    if RANK.search(q) and ENTITY.search(q) and not MEASURE.search(q):
        return Clarification("vague_rank", "Best by which measure?", measure_options(profile))
    return None


def resolve_answer(answer: str, options: list) -> str:
    """Map a spoken answer to one of the offered options (fuzzy); otherwise return the answer as said."""
    from rapidfuzz import fuzz, process
    a = answer.strip().lower().rstrip(".")
    if not options:
        return answer.strip()
    ordinal = {"first": 0, "1": 0, "one": 0, "second": 1, "2": 1, "two": 1, "third": 2, "3": 2, "three": 2, "fourth": 3, "4": 3, "four": 3}
    for w, i in ordinal.items():
        if re.fullmatch(rf"(?:the |option |number )?{w}(?: one| option)?", a) and i < len(options):
            return options[i]
    best = process.extractOne(a, [o.lower() for o in options], scorer=fuzz.token_set_ratio, score_cutoff=70)
    if best:
        return options[best[2]]
    return answer.strip()


FOLLOW = re.compile(
    r"^(?:and |ok |okay |now |then |so |also )*(?:"
    r"break (?:it|that|this) (?:down|up)|split (?:it|that|this)|group (?:it|that|this)|same (?:thing |question |for |but |again)|"
    r"what about|how about|(?:and )?for (?:last|this|the previous|previous|each|every|2\d{3}|19\d{2})|only (?:for|in|the)|just (?:for|the|in)|"
    r"instead|but (?:only|for|in|by)|exclude|without|including|filter|sort|order (?:it|them|that)|limit|show (?:me )?(?:only|just|more|less)\b|"
    r"(?:make|turn) (?:it|that)|change (?:it|that)|compare (?:it|that|them)|add|drop|remove|per |by |in (?:2\d{3}|19\d{2})|for (?:2\d{3}|19\d{2})|"
    r"the same|those|them|that one|these)", re.I)
PRONOUN = re.compile(r"\b(it|that|those|them|these|same|previous|above|earlier)\b", re.I)


def looks_like_followup(question: str, has_previous: bool) -> bool:
    if not has_previous:
        return False
    q = question.strip().lower()
    if FOLLOW.match(q):
        return True
    return bool(PRONOUN.search(q)) and len(q.split()) <= 9
