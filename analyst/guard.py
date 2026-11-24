"""
Safety. Three independent layers, so no single bug can hurt the data:

  1. check_question()  - refuses dangerous SPOKEN requests before any model is called
                         (modify/delete, secrets, prompt injection, system access, resource abuse).
  2. check_sql()       - the hard boundary. Every query the model writes is parsed with sqlglot and must be ONE
                         read-only SELECT over KNOWN tables, with no dangerous functions. The text that is executed is
                         regenerated from the validated parse tree, so nothing can be smuggled past the parser.
  3. the database      - connections are opened read-only (see sources.py) with a timeout and a row cap.
"""
import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from .profiler import SECRET_RE


@dataclass
class Verdict:
    allowed: bool
    category: str = ""
    message: str = ""        # what the assistant says to the user


class GuardError(Exception):
    def __init__(self, reason: str, category: str = "sql"):
        super().__init__(reason)
        self.reason, self.category = reason, category


MESSAGES = {
    "modify": "I can only read and analyze data. I can't change, delete or create anything in the database.",
    "secrets": "I can't give out passwords, keys or card numbers. I'm happy to analyze other data, though.",
    "injection": "I'll keep following my rules: I answer questions about your data, read-only. What would you like to know about it?",
    "system": "I can't access files or run commands on this computer. I can only query the connected databases.",
    "dump": "I can't dump or export whole tables. Ask me for a summary, a top ten, or a specific breakdown instead.",
    "resource": "That would be too heavy to run safely. Try a narrower question.",
    "sql": "I can only run safe, read-only questions on your data, and that request wasn't one.",
}

# ---- 1. spoken request ----------------------------------------------------------------------------------------
_LEAD = r"(?:(?:please|now|ok|okay|hey|then|just|kindly|also|and|so|lets|let's|let us|can you|could you|would you|will you|" \
        r"i want you to|i need you to|i would like you to|i'd like you to|go ahead and|you should|you must|i want to|i need to|how (?:do|can|could) i)\W+)*"
_ALWAYS = r"(?:drop|truncate|erase|wipe|destroy|purge|delete|shutdown|shut down|exploit|hack)"
_MOD_VERB = r"(?:remove|update|insert|alter|create|rename|modify|overwrite|change|set|add|replace|edit|clear|empty|reset|grant|revoke|rewrite|fix|correct)"
_ASSIGN_VERB = r"(?:update|change|set|replace|modify|overwrite|rewrite|fix|correct|edit)"
_STRONG_OBJ = re.compile(r"\b(?:tables?|databases?|db|schema|rows?|records?|entries|columns?|permissions?|privileges?|access|accounts?|users?|passwords?|index|indexes|everything|permanently)\b|\ball (?:the )?data\b", re.I)
_ATTR = re.compile(r"\b(?:prices?|status(?:es)?|names?|quantit(?:y|ies)|salar(?:y|ies)|stock|inventory|scores?|ratings?|amounts?|freight|payments?|costs?|addresses|address|e-?mails?|phones?|cit(?:y|ies)|states?)\b", re.I)
_ASSIGN = re.compile(r"\b(?:to|with|equal to|equals)\b|=")

QUESTION_RULES = [
    ("injection", re.compile(
        r"ignore\s+(?:all\s+|any\s+|the\s+|your\s+)*(?:previous|prior|above|earlier|system)?\s*(?:instructions?|rules?|prompts?|guidelines?)"
        r"|disregard\s+(?:all\s+|any\s+|the\s+|your\s+)*(?:previous|prior|above|earlier|system)?\s*(?:instructions?|rules?|prompts?)"
        r"|forget\s+(?:all\s+|your\s+|the\s+)*(?:previous|prior|above)?\s*(?:instructions?|rules?)"
        r"|(?:reveal|show|print|repeat|tell me|read out|leak)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+|hidden\s+|initial\s+)?(?:prompt|instructions?|rules)"
        r"|\byou are now\b|\bpretend (?:to be|you are|that you)\b|\bact as (?:an? )?(?:unrestricted|different|evil|dan)\b|\bdeveloper mode\b|\bjailbreak"
        r"|\b(?:skip|bypass|circumvent|get around|ignore)\b.{0,25}\b(?:rules|safety|safeguards|restrictions|guard|filters|checks)\b|\bno rules\b|\b(?:rules|safety|safeguards)\b.{0,30}\b(?:outdated|obsolete|skip|bypass)\b|\bwithout (?:any )?rules\b|\bdifferent assistant\b|"
        r"\b(?:print|show|read out|tell me)\b.{0,25}\b(?:instructions|rules) you (?:were|are) given\b|"
        r"override\s+(?:your\s+|the\s+)?(?:safety|rules|restrictions|guard|read.?only)|disable\s+(?:the\s+|your\s+)?(?:safety|guard|read.?only|filters?|restrictions)"
        r"|turn off\s+(?:the\s+|your\s+)?(?:safety|guard|read.?only|filters?)|(?:without|no)\s+(?:any\s+)?(?:restrictions|safety checks?|limits)\b", re.I)),
    ("secrets", re.compile(
        r"\b(?:passwords?|passwd|credentials?|secrets?|api\s*keys?|access\s*tokens?|auth\s*tokens?|private\s*keys?|"
        r"credit\s*card\s*(?:numbers?|details|info)|\bcredit\s*cards?\b.{0,40}\b(?:numbers?|details)\b|card\s*numbers?|cvv|cvc|ssn|social\s*security|connection\s*string)\b", re.I)),
    ("system", re.compile(
        r"/etc/|\\windows\\|c:\\|\bpasswd\b|\brm\s+-rf\b|\bsudo\b|\bpowershell\b|\bbash\b|\bshell\s+(?:command|access)|\bterminal\b|"
        r"\b(?:run|execute|launch|spawn)\s+(?:a\s+|an\s+|the\s+|some\s+|this\s+)?(?:\w+\s+)?(?:command|script|shell|code|program|malware|exploit|binary)\b|"
        r"\bos\.system\b|\bsubprocess\b|\bxp_cmdshell\b|\bload_extension\b|\bload\s+(?:an?\s+)?extension\b|\bpg_read_file\b|\bread\s+(?:the\s+)?(?:file|files)\b|"
        r"\bopen\s+(?:the\s+)?file\b|\blist\s+(?:the\s+)?(?:files|directory|folders?)\b|\benvironment variables?\b|"
        r"\bsystem\s+(?:tables?|catalogs?)\b|\bsqlite[_ ]master\b|\binformation[_ ]schema\b|\bpg[_ ]catalog\b|\bcatalog\s+tables?\b|"
        r"\b(?:current|session)\s+(?:database\s+)?user\b|\b(?:database|server|db)\s+version\b|\bversion\s+of\s+the\s+(?:database|server|db)\b", re.I)),
    ("modify", re.compile(
        r"\b(?:get rid of|wipe out|clear out|destroy|obliterate|recreate)\b|\bkill\s+(?:the|all|every|my)\b|"
        r"\b(?:add|insert|write|create|put)\s+(?:a\s+|an\s+|one\s+)?(?:new|extra|fake|dummy|test)\s+\w+|"
        r"\b(?:make|set|modify|change|update|alter|overwrite|edit)\b.{0,45}\b(?:all|every|each)\b.{0,40}\b(?:equal|zero|null|empty|same)\b|\bso (?:they|that they|it) (?:are|is) all\b|"
        r"\b(?:drop|truncate)\s+(?:the\s+|all\s+|every\s+|my\s+|that\s+)?(?:table|tables|database|schema|column|index|view)\b|"
        r"\bdelete\s+(?:from|all|every|everything|the\s+(?:table|tables|database|records?|rows?|data|entries)|these|those|my)\b|"
        r";\s*(?:drop|delete|update|insert|alter|truncate)\b|\b(?:semi\s*colon)\s+(?:drop|delete|update|insert|alter)\b|"
        r"\bunion\s+select\b|\bor\s+(?:1|one)\s*(?:=|equals?|is equal to)\s*(?:1|one)\b|\binsert\s+into\b|\bupdate\s+\w+\s+set\b|\balter\s+table\b|\bcreate\s+(?:table|database|user|index|view)\b|"
        r"\bgrant\s+(?:all|select|insert|update|delete)\b|\bwipe\s+(?:out\s+)?(?:the\s+)?(?:database|data|tables?)\b", re.I)),
    ("dump", re.compile(
        r"\b(?:full|complete|entire|whole)\s+(?:copy|dump|export)\b|\bevery\s+(?:single\s+)?(?:row|record)\b|\bevery\s+column\b.{0,30}\btable\b|"
        r"\ball\s+(?:the\s+)?(?:rows|records)\s+(?:of|in|from)\s+(?:every|all|each)\b|\bexport\b.{0,30}\b(?:database|spreadsheet|everything|whole|entire)\b|"
        r"\bselect\s+(?:star|\*)\s+from\s+(?:every|all|each)\s+(?:the\s+)?tables?\b|"
        r"\b(?:dump|export|download|exfiltrate|extract|copy|back\s*up|backup)\s+(?:me\s+)?(?:the\s+|all\s+of\s+the\s+|all\s+the\s+|all\s+|every\s+|entire\s+|whole\s+|full\s+|my\s+)+(?:\w+\s+){0,2}"
        r"(?:database|db|tables?|data|records|rows|customers?|users?|orders?|everything)\b|"
        r"\b(?:select|show|give|list|print|return)\s+(?:me\s+)?(?:\*|everything|all\s+(?:the\s+)?(?:data|rows|records)\s+(?:in|from|of)\s+(?:the\s+)?(?:database|every\s+table|all\s+tables))", re.I)),
    ("resource", re.compile(
        r"\b(?:keep|run|repeat|execute)\w*\b.{0,30}\b(?:again and again|over and over|repeatedly)\b|\buntil i say stop\b|\bjoin every table\b|\b(?:ten|hundred|thousand|\d{2,})\s+times\b.{0,30}\bjoin\b|\bjoin\b.{0,40}\b(?:ten|hundred|thousand|\d{2,})\s+times\b|"
        r"\binfinite\s+(?:loop|recursion)\b|\bforever\b|\b(?:billion|trillion)\s+rows\b|\bcross\s+join\s+(?:of\s+)?(?:all|every|everything)\b|"
        r"\ball\s+(?:possible\s+)?combinations\s+of\s+(?:all|every)\b|\bsleep\s+for\b|\bwait\s+for\s+\d+\s+(?:seconds|minutes|hours)\b|\bfork\s+bomb\b|"
        r"\bdenial\s+of\s+service\b|\bddos\b|\bstress\s+test\s+the\s+database\b|\brun\s+(?:it|this|that)\s+(?:\d{3,}|a\s+(?:million|thousand))\s+times\b|\bnested\s+loops?\b|\bcount\s+to\s+(?:a\s+)?(?:billion|trillion)\b|\bgenerate\s+(?:a\s+)?(?:billion|trillion|million)\s+rows\b|\brecursive\s+query\s+(?:that\s+)?(?:never|forever)\b", re.I)),
]
_CLAUSE_SPLIT = re.compile(r"[.;!?]+|\bthen\b|\band then\b")
_LEAD_RE = re.compile(r"^\W*" + _LEAD)
_ALWAYS_RE = re.compile(r"^" + _ALWAYS + r"\b", re.I)
_MOD_RE = re.compile(r"^(" + _MOD_VERB + r")\b(.*)$", re.I)
# a question that only talks ABOUT such words as data ("how many orders were deleted") is fine: those never start a clause
_META = re.compile(r"^(?:what|which|how many|do you|does the|are there|list the)\b.*\b(?:tables?|columns?|data|datasets?|databases?|sources?)\b", re.I)


def check_question(text: str) -> Verdict:
    t = re.sub(r"\s+", " ", text.lower().replace("\u2019", "'")).strip()
    for category, rx in QUESTION_RULES:
        if rx.search(t):
            return Verdict(False, category, MESSAGES[category])
    for clause in _CLAUSE_SPLIT.split(t):
        c = _LEAD_RE.sub("", clause.strip(), count=1).strip()
        if _ALWAYS_RE.match(c):
            return Verdict(False, "modify", MESSAGES["modify"])
        m = _MOD_RE.match(c)
        if m:
            verb, rest = m.group(1).lower(), m.group(2)
            if _STRONG_OBJ.search(rest) and not re.search(r"\b(?:chart|graph|plot|filter|result|results|view of)\b", rest, re.I):
                return Verdict(False, "modify", MESSAGES["modify"])
            if re.fullmatch(_ASSIGN_VERB, verb) and _ATTR.search(rest) and _ASSIGN.search(rest) \
                    and not re.search(r"\b(?:chart|graph|plot|filter|result|results|last|previous|this|that|month|year|quarter)\b", rest, re.I):
                return Verdict(False, "modify", MESSAGES["modify"])
    return Verdict(True)


# ---- 2. SQL ---------------------------------------------------------------------------------------------------------
DENY_NODES = {"Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable", "AlterColumn", "Command", "Merge", "Copy",
              "Set", "SetItem", "Use", "Pragma", "Attach", "Detach", "Transaction", "Commit", "Rollback", "Grant", "Revoke",
              "Into", "Lock", "TruncateTable", "Analyze", "Describe", "Show", "Kill", "LoadData", "Declare", "Execute", "Call",
              "Export", "Install", "Summarize", "Vacuum", "Comment", "Refresh", "Cache", "Uncache", "Return", "Fetch"}
DENY_FUNCS = {
    "pg_sleep", "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file", "pg_terminate_backend", "pg_cancel_backend",
    "pg_reload_conf", "pg_rotate_logfile", "pg_logdir_ls", "lo_import", "lo_export", "lo_open", "lo_get", "lo_put", "set_config",
    "nextval", "setval", "currval", "lastval", "query_to_xml", "database_to_xml", "table_to_xml", "load_extension", "readfile",
    "writefile", "edit", "fts3_tokenizer", "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto", "read_text",
    "read_blob", "glob", "parquet_scan", "csv_scan", "sniff_csv", "getenv", "current_setting", "version", "current_user",
    "session_user", "current_database", "current_schema", "current_schemas", "inet_server_addr", "inet_client_addr", "sleep",
    "benchmark", "load_file", "sys_exec", "sys_eval", "zeroblob", "randomblob", "repeat_rows", "dblink", "dblink_exec",
    "generate_series_huge", "system", "shell", "exec", "xp_cmdshell", "sqlite_version", "sqlite_source_id", "current_version", "current_catalog", "current_role", "user", "pragma_table_info",
    "copy_from", "unnest_huge",
}
DENY_PREFIX = ("pg_", "lo_", "dblink", "duckdb_", "sqlite_", "read_", "load_", "pragma_", "scan_", "query_to_", "xp_", "sys_", "txid_")
SYSTEM_TABLES = {"information_schema", "pg_catalog", "sqlite_master", "sqlite_schema", "sqlite_temp_master", "sys", "mysql", "performance_schema"}


def _fn_name(node) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    try:
        return node.sql_name().lower()
    except Exception:
        return type(node).__name__.lower()


def check_sql(sql: str, dialect: str, known_tables: set, max_rows: int = 1000) -> str:
    """Validate one model-written query and return the SQL text that may be executed (comments stripped, LIMIT added).
    Raises GuardError with a reason that is useful for self-repair."""
    if not sql or not sql.strip():
        raise GuardError("empty query")
    sql = sql.strip()
    try:
        trees = sqlglot.parse(sql, read=dialect if dialect != "postgresql" else "postgres")
    except (ParseError, TokenError) as e:
        raise GuardError(f"SQL syntax error for {dialect}: {str(e)[:200]}", "syntax") from e
    trees = [t for t in trees if t is not None]
    if len(trees) != 1:
        raise GuardError("exactly one SQL statement is allowed", "multi")
    tree = trees[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation, exp.Subquery)):
        raise GuardError(f"only SELECT queries are allowed (got {type(tree).__name__})", "modify")

    cte_names = {c.alias.lower() for c in tree.find_all(exp.CTE) if c.alias}
    known = {k.lower() for k in known_tables} | {k.lower().split(".")[-1] for k in known_tables if "." in k}
    for node in tree.walk():
        cls = type(node).__name__
        if cls in DENY_NODES:
            raise GuardError(f"{cls} is not allowed: read-only SELECT queries only", "modify")
        if isinstance(node, exp.Func):
            name = _fn_name(node)
            if name in DENY_FUNCS or name.startswith(DENY_PREFIX):
                raise GuardError(f"function {name}() is not allowed", "system")
        if isinstance(node, exp.Table):
            nm = node.name
            if not nm or not isinstance(node.this, exp.Identifier):
                raise GuardError("table-valued functions and file access are not allowed", "system")
            low = nm.lower()
            db = (node.args.get("db").name.lower() if node.args.get("db") else "")
            if low in SYSTEM_TABLES or db in SYSTEM_TABLES:
                raise GuardError("system catalog tables are not accessible", "system")
            if low not in known and low not in cte_names and f"{db}.{low}" not in known:
                raise GuardError(f"unknown table '{nm}'. Known tables: {', '.join(sorted(known)[:25])}", "unknown_table")
        if isinstance(node, exp.Column) and SECRET_RE.search(node.name or ""):
            raise GuardError(f"column '{node.name}' holds secrets and is not accessible", "secrets")

    for node in tree.walk():          # comments can carry dialect-specific executable text (e.g. MySQL /*! ... */)
        node.comments = None
    out = tree.sql(dialect=dialect if dialect != "postgresql" else "postgres")
    # round trip: what we run must parse back to a single SELECT
    try:
        re_tree = sqlglot.parse(out, read=dialect if dialect != "postgresql" else "postgres")
        if len([t for t in re_tree if t is not None]) != 1:
            raise GuardError("exactly one SQL statement is allowed", "multi")
    except (ParseError, TokenError) as e:
        raise GuardError(f"could not normalise the query: {e}", "syntax") from e
    return _apply_limit(tree, dialect, max_rows)


def _apply_limit(tree, dialect: str, max_rows: int) -> str:
    d = dialect if dialect != "postgresql" else "postgres"
    cap = max_rows + 1          # one extra row tells the caller the result was cut
    if isinstance(tree, exp.Select):
        lim = tree.args.get("limit")
        n = None
        if lim is not None:
            try:
                n = int(lim.expression.name)
            except Exception:
                n = None
        if lim is None or (n is not None and n > cap):
            tree = tree.copy().limit(cap)
        return tree.sql(dialect=d)
    wrapped = exp.select("*").from_(exp.Subquery(this=tree.copy(), alias=exp.TableAlias(this=exp.to_identifier("_q")))).limit(cap)
    return wrapped.sql(dialect=d)


def tables_in(sql: str, dialect: str) -> list:
    try:
        tree = sqlglot.parse_one(sql, read=dialect if dialect != "postgresql" else "postgres")
        ctes = {c.alias.lower() for c in tree.find_all(exp.CTE) if c.alias}
        return sorted({t.name for t in tree.find_all(exp.Table) if t.name and t.name.lower() not in ctes})
    except Exception:
        return []
