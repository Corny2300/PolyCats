"""Annotate BoardGameGeek descriptions with one local LLM via Ollama. Reads games_to_annotate.xlsx and writes games_annotated.xlsx (same columns, filled in). """

import argparse
import json
import os
import re
import signal
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openpyxl

HERE = Path(__file__).parent
INPUT = HERE / "games_to_annotate.xlsx"
OUTPUT = HERE / "games_annotated.xlsx"
# On the HPC the job script sets OLLAMA_HOST to a free port
_host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
OLLAMA_URL = (_host if _host.startswith("http") else f"http://{_host}") + "/api/chat"
DEFAULT_MODEL = os.environ.get("ANNOTATE_MODEL", "qwen3.6:27b")
NUM_CTX = 8192 # tokens the model can see + write; raised with --num-ctx (thinking needs more)

BINARY = ["IsCoherent", "ClearObjective", "ClearWin", "MultipInteract"]
LABELS = BINARY + ["Confidence"]

SYSTEM_PROMPT = """You are an annotator of board game descriptions from BoardGameGeek.com.
You read ONE description and rate the TEXT on 5 metrics.

STRICT RULE: judge ONLY what is written in the description. Do not use anything you may
already know about the game, its publisher, its popularity or its rules from elsewhere.
If something is not stated in the text, treat it as not stated.

NOTE ON [GAME]: before you see the description, every occurrence of the game's name (as a
whole word) has been replaced by the placeholder [GAME], so that you judge the text and not a
title you might recognise. [GAME] is NOT part of the original text: read it as if the real
name were there, and never count it against IsCoherent, readability or Confidence. Parts of
the name (e.g. a subtitle or a shortened name) may still appear unmasked; ignore any
recognition they trigger and still judge only the text.

Metrics (binary metrics: 1 = yes, 0 = no):

IsCoherent (0/1): Is the description coherent, mostly grammatically correct, and easily readable?

ClearObjective (0/1): Does the description make clear WHAT the players are trying to do in the
game, i.e. the goal or task they pursue (e.g. "build the most prosperous city", "reduce global
emissions", "capture the opponent's pieces")? This can be 1 even if the text never says exactly
how the game is won or ended.

ClearWin (0/1): Does the description explicitly say HOW the game is won and/or lost (a concrete
victory/defeat condition or end-of-game scoring rule, e.g. "the player with the most points wins",
"the first player to bring four sailors home wins", "the last player with cards loses", "if the
temperature gets too high, everyone loses")? Be strict:
  - 1 only if a reader could tell, at the end of a game, who won or lost from the stated rule.
  - 0 if the win is only described vaguely or thematically ("the winner needs enough power and
    territory", "who will rule the city?", "become the greatest hero") without saying what is
    measured or what ends the game.
  - 0 if there is only a general goal and no stated win/lose condition.

MultipInteract (0/1): Does the description say how players interact with each other (e.g. they
compete, cooperate, trade, negotiate, attack each other, or explicitly have no interaction)?

Confidence (1/2/3): How well would a reader understand the game from this description alone?
  1 = does not understand what the game is about and cannot imagine the setting; also use 1 if
      the description is unreadable or empty.
  2 = somewhat understands what the game is about, but is still confused on certain aspects.
  3 = clearly understands what the game is about and what to expect.
Be strict with Confidence. Imagine a reader who has NEVER played any other game:
  - 3 only if the text itself explains what players physically do (the core actions/turn) AND
    what they are aiming for. Theme, setting, player count and box contents alone are not enough.
  - If the text relies on another game to explain itself ("based on the classic X", "like X but
    for 5 players") and does not explain that game's rules, the reader cannot understand those
    parts: use at most 2 (or 1 if almost nothing else is explained).
  - Mostly flavour text, history or marketing with only a vague hint of mechanics: 2 at most.
  - Use 3 only when nothing important is left unclear; when in doubt between 2 and 3, choose 2.
  - Checklist for 3 — ALL three must be explained in the text, otherwise use 2 at most:
      (a) what the game is about (setting/theme or type of game),
      (b) what a player concretely does on a turn — specific actions, not just genre labels such
          as "hand management", "deduction", "worker placement", "area control", "tile laying";
      (c) how the game ends or is won.

CALIBRATION (important): most BoardGameGeek descriptions are written to advertise the game, not
to teach it, and usually leave out at least one of: the goal, the win condition, how players
interact, or what a turn looks like. A perfect annotation (all four binary metrics = 1 AND
Confidence = 3) should therefore be RARE — only for descriptions that read almost like a short
summary of the rules. Never give a 1 by default: every 1 needs explicit evidence in the text.
  - ClearObjective: a theme, a genre label or a list of components is not an objective; the text
    must say what players are trying to achieve.
  - MultipInteract: player count ("for 2-4 players"), the word "opponent" or a scoring comparison
    alone is NOT enough; the text must say how players relate to or affect each other (e.g. they
    compete for X, cooperate, trade, attack, block, steal, bid against each other, or play alone
    with no interaction).

HOW TO ANSWER: for each metric, BEFORE choosing the label, write its reasoning in two parts:
  "Evidence: ..." quote the exact words from the description that matter for this metric
                  (or write "Evidence: none" if the text says nothing about it);
  "Check: ..."    one or two sentences comparing that evidence with the rule above, including
                  what is missing or vague and whether you relied on any outside knowledge.
Only then give the labels, which must follow from your Check. In particular: if your Check
calls the win/loss condition vague, unclear, thematic or not exactly measurable, ClearWin MUST be
0; if your Check says something important is unclear, Confidence cannot be 3.

CHECKLIST: after the reasoning and BEFORE the labels, fill in "checklist" with 0/1 answers:
  about_clear              1 if the text makes clear what the game is about (theme or type of game)
  turn_actions_explained   1 if the text says what a player concretely does on a turn (specific
                           actions, not just genre labels)
  end_or_win_explained     1 if the text says how the game ends or how it is won/lost
  win_exact                1 only if the win/loss condition is exact and measurable (you could
                           decide who won); 0 if it is missing, vague, thematic or only implied
  important_unclear        1 if ANYTHING important is vague, missing, implied or "not specified"
                           (if your Check uses words like "though", "vague", "implied",
                           "not specified", "somewhat", this is 1)
These are enforced automatically: ClearWin is set to 0 when win_exact = 0, and Confidence is
capped at 2 unless about_clear, turn_actions_explained and end_or_win_explained are all 1 and
important_unclear is 0. Answer the checklist honestly; do not adjust it to reach a label.
Binary labels must be exactly 0 or 1. Confidence must be exactly 1, 2 or 3."""

CHECKS = ["about_clear", "turn_actions_explained", "end_or_win_explained", "win_exact",
          "important_unclear"]

FEW_SHOT = [
    (
        "[GAME] is a co-operative game about climate action. Each player controls a world power, "
        "deploying policies and technologies to both dismantle the engine of global heating and to "
        "build resilient societies that protect people from life-threatening crises.\n\n"
        "If the global temperature gets too high, or if too many people from any world power are in "
        "crisis, everyone loses. But if you work together to draw down global emissions to net-zero, "
        "you all win!",
        {"IsCoherent": 1, "ClearObjective": 1, "ClearWin": 1, "MultipInteract": 1, "Confidence": 3},
        {
            "IsCoherent": "Evidence: two short, grammatical paragraphs. Check: well-written and easy to read.",
            "ClearObjective": "Evidence: 'dismantle the engine of global heating and to build resilient societies'. Check: the goal of the players is stated.",
            "ClearWin": "Evidence: 'If the global temperature gets too high ... everyone loses', 'draw down global emissions to net-zero, you all win'. Check: concrete win and loss conditions.",
            "MultipInteract": "Evidence: 'a co-operative game', 'if you work together'. Check: players cooperate.",
            "Confidence": "Evidence: roles (world powers), actions (deploying policies and technologies), win/loss. Check: theme, actions and end conditions are all explained, nothing important unclear.",
        },
    ),
    (
        "[GAME] is a game of Euro-inspired tactical combat in a persistent world of shifting motives. "
        "Players will take on the roles of wandering adventurers with their own special sets of skills "
        "and their own reasons for traveling to this dark corner of the world. Players must work "
        "together out of necessity to clear out menacing dungeons and forgotten ruins. In the process, "
        "they will enhance their abilities with experience and loot, discover new locations to explore "
        "and plunder, and expand an ever-branching story fueled by the decisions they make.\n"
        "This is a game with a persistent and changing world that is ideally played over many game "
        "sessions. After a scenario, players will make decisions about what to do next, which will "
        "determine how the story continues, kind of like a \"Choose Your Own Adventure\" book. Playing "
        "through a scenario is a co-operative affair where players will fight against automated "
        "monsters using an innovative card system to determine the order of play and what a player "
        "does on their turn.\n\n"
        "Each turn, a player chooses two cards to play out of their hand. The number on the top card "
        "determines their initiative for the round. Each card also has a top and bottom power, and "
        "when it is a player's turn in the initiative order, they determine whether to use the top "
        "power of one card and the bottom power of the other, or vice-versa. Players must be careful, "
        "though, because over time they will permanently lose cards from their hands. If they take too "
        "long to clear a dungeon, they may end u exhausted and be forced to retreat.",
        {"IsCoherent": 1, "ClearObjective": 0, "ClearWin": 0, "MultipInteract": 1, "Confidence": 2},
        {
            "IsCoherent": "Evidence: long but well-structured paragraphs, one typo ('end u exhausted'). Check: mostly grammatical and readable.",
            "ClearObjective": "Evidence: 'clear out menacing dungeons', 'enhance their abilities', 'expand an ever-branching story'. Check: lists activities, but no single overall goal of the game.",
            "ClearWin": "Evidence: 'they may end u exhausted and be forced to retreat'. Check: that is a setback within a scenario, not a stated win or loss condition.",
            "MultipInteract": "Evidence: 'Players must work together', 'a co-operative affair'. Check: players cooperate.",
            "Confidence": "Evidence: setting, card-based turns and initiative are explained. Check: how to play is clear, but what you ultimately aim for is not, so somewhat unclear.",
        },
    ),
    (
        "The most common rule set in games sold commercially as Mancala is for this game of [GAME]. "
        "Mancala is actually a whole family of games. [GAME] was invented in 1940 by an American, "
        "William Champion Jr.. He started selling the game in 1944, patented the rules in the 1950's, "
        "and founded the [GAME] Game Co. in 1958.\n\n"
        "The game is played on a board of two rows, each consisting of six round pits. The rows have a "
        "large store at either end called the [GAME]. A player owns the six pits closest to them and the "
        "[GAME] on their right side.\n\n"
        "The game is started with four (4) seeds in each pit. A player takes all the seeds from one of "
        "their pits, and then they are distributed one by one, counterclockwise, in the pits and the "
        "player's own [GAME], but not into the opponent's store ([GAME]). If the last seed is dropped into "
        "an opponent's pit or a non-empty pit of the player, the move ends without anything being "
        "captured. If the last seed falls into the player's [GAME], they must move again. If the last seed "
        "is put into an empty pit owned by the player, they capture all contents of the opposite pit "
        "together with the capturing piece and puts them in their [GAME]. If the opposite pit is empty, "
        "nothing is captured. A capture ends the move.\n\n"
        "The game ends when one player no longer has any seeds in any of their holes. The remaining "
        "pieces are captured by their adversary. The player who has captured the most pieces is declared "
        "the winner.\n\n"
        "Variants:\n\n"
        "Beginners may start with 3 seeds in each pit, but the game can also be played with 5 or 6 seeds "
        "in each pit. William Champion Jr. recommended the expert game with 6 in each pit.\n\n"
        "In the Philippines Version (called Sungka locally) the game is often played with small shells, "
        "there are 7 pits on each side as well as the Home and the game is started with 7 shells in each pit.",
        {"IsCoherent": 0, "ClearObjective": 0, "ClearWin": 1, "MultipInteract": 1, "Confidence": 3},
        {
            "IsCoherent": "Evidence: 'Jr..', 'they capture ... and puts them', 'holes' used next to 'pits', 'the Home' never introduced, run-on last sentence 'small shells, there are 7 pits'. Check: the rules can be followed, but the text has grammar errors and inconsistent terms, so it is not mostly grammatically correct and easily readable.",
            "ClearObjective": "Evidence: none stated as a goal; the text describes sowing seeds, extra moves and captures, and at the end 'The player who has captured the most pieces is declared the winner'. Check: the text explains the moves and the end rule, but never says what players are trying to achieve during play, so no objective is stated.",
            "ClearWin": "Evidence: 'The game ends when one player no longer has any seeds in any of their holes', 'The player who has captured the most pieces is declared the winner'. Check: exact end condition and a measurable win rule; a reader could tell who won.",
            "MultipInteract": "Evidence: 'they capture all contents of the opposite pit', 'not into the opponent's store', 'The remaining pieces are captured by their adversary'. Check: players compete and capture seeds from each other's side.",
            "Confidence": "Evidence: board and setup, a full description of a move (sowing, extra turn, capture), end condition and winner. Check: the setting, what a player does on a turn and how the game is won are all explained in the text; nothing needed to play is left out.",
        },
    ),
]


def name_variants(name: str) -> list:
    """Forms of the title that descriptions commonly use, longest first."""
    name = str(name).strip()
    v = {name}
    v.add(re.sub(r"\s*\([^)]*\)", "", name).strip()) # "Odin's Ravens (Second Edition)" -> "Odin's Ravens"
    for x in list(v):
        v.add(re.sub(r"\s*:\s*", " ", x)) # "Machi Koro: Legacy" -> "Machi Koro Legacy"
        v.add(x.replace("&", "and")) # "David & Goliath" -> "David and Goliath"
        if ":" in x:
            prefix = x.split(":")[0].strip() # "Machi Koro: Legacy" -> "Machi Koro"
            if len(prefix.split()) >= 2: # one-word prefixes ("Samurai") are too generic
                v.add(prefix)
    return sorted((x for x in v if x), key=len, reverse=True)


def mask_name(text: str, name: str) -> str:
    """Replace the game's title with [GAME].

    - Whole words only, and not inside hyphenated words: "Go" must not turn "good" into
      "[GAME]od", and "Carrom-men" (the pieces) stays as it is.
    - Case-sensitive (plus ALL-CAPS), because titles are capitalised: "the best mining colony"
      in the text of the game "Mining Colony" is an ordinary phrase and stays readable.
    """
    if not name:
        return text
    forms = []
    for v in name_variants(name):
        forms += [v, v.upper()]
    alts = "|".join(r"\s+".join(map(re.escape, f.split())) for f in dict.fromkeys(forms))
    return re.sub(rf"(?<![\w-])(?:{alts})(?![\w-])", "[GAME]", text)


def clean(text: str) -> str:
    text = re.sub(r"&#?\w+;", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def response_schema() -> dict:
    reasoning = {
        "type": "object",
        "properties": {k: {"type": "string"} for k in LABELS},
        "required": LABELS,
    }
    checklist = {
        "type": "object",
        "properties": {k: {"type": "integer", "enum": [0, 1]} for k in CHECKS},
        "required": CHECKS,
    }
    labels = {k: {"type": "integer", "enum": [0, 1]} for k in BINARY}
    labels["Confidence"] = {"type": "integer", "enum": [1, 2, 3]}
    return {
        "type": "object",
        "properties": {"reasoning": reasoning, "checklist": checklist, **labels},
        "required": ["reasoning", "checklist", *LABELS],
    }


# Checklist answers for the worked examples, in the same order as FEW_SHOT.
FEW_SHOT_CHECKLISTS = [
    # Daybreak
    {"about_clear": 1, "turn_actions_explained": 1, "end_or_win_explained": 1, "win_exact": 1, "important_unclear": 0},
    # Gloomhaven
    {"about_clear": 1, "turn_actions_explained": 1, "end_or_win_explained": 0, "win_exact": 0, "important_unclear": 1},
    # Kalah
    {"about_clear": 1, "turn_actions_explained": 1, "end_or_win_explained": 1, "win_exact": 1, "important_unclear": 0},
]


def build_messages(description: str) -> list:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for (text, labels, reasons), checklist in zip(FEW_SHOT, FEW_SHOT_CHECKLISTS):
        msgs.append({"role": "user", "content": f"Description:\n\"\"\"\n{text}\n\"\"\""})
        msgs.append({"role": "assistant",
                     "content": json.dumps({"reasoning": reasons, "checklist": checklist, **labels})})
    msgs.append({"role": "user", "content": f"Description:\n\"\"\"\n{description}\n\"\"\""})
    return msgs


def validate(obj: dict) -> dict:
    """Return the 5 labels as strict ints, or raise ValueError."""
    out = {}
    for k in LABELS:
        v = obj.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise ValueError(f"{k}: bad value {v!r}")
        v = int(str(v).strip())
        allowed = (1, 2, 3) if k == "Confidence" else (0, 1)
        if v not in allowed:
            raise ValueError(f"{k}: {v} not in {allowed}")
        out[k] = v
    return out


def validate_checklist(obj: dict) -> dict:
    cl = obj.get("checklist")
    if not isinstance(cl, dict):
        raise ValueError("checklist missing")
    out = {}
    for k in CHECKS:
        v = int(str(cl.get(k)).strip())
        if v not in (0, 1):
            raise ValueError(f"checklist {k}: {v} not in (0, 1)")
        out[k] = v
    return out


def enforce_checklist(labels: dict, cl: dict) -> tuple:
    """Apply the hard rules. Returns (final labels, list of adjustments made)."""
    labels, changes = dict(labels), []
    if cl["win_exact"] == 0 and labels["ClearWin"] == 1:
        labels["ClearWin"] = 0
        changes.append("ClearWin 1->0 (win_exact=0)")
    full = (cl["about_clear"] and cl["turn_actions_explained"] and cl["end_or_win_explained"]
            and not cl["important_unclear"])
    if not full and labels["Confidence"] == 3:
        labels["Confidence"] = 2
        changes.append("Confidence 3->2 (checklist not complete)")
    return labels, changes


def call_ollama(model: str, messages: list, think: bool) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "format": response_schema(),
        "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX},
        "keep_alive": "30m", # keep the model in GPU memory between games
    }
    if think is not None:
        payload["think"] = think
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(json.loads(r.read())["message"]["content"])
    except urllib.error.HTTPError as e:
        # Models without a thinking mode reject the "think" field: retry without it.
        if think is not None and "think" in e.read().decode(errors="ignore").lower():
            return call_ollama(model, messages, None)
        raise


def annotate(model: str, description: str, think, retries: int = 3) -> dict:
    last_err = None
    for _ in range(retries):
        try:
            raw = call_ollama(model, build_messages(description), think)
            model_labels, checklist = validate(raw), validate_checklist(raw)
            labels, changes = enforce_checklist(model_labels, checklist)
            return {"labels": labels, "model_labels": model_labels, "checklist": checklist,
                    "adjustments": changes, "reasoning": raw.get("reasoning", {})}
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            last_err = e
    raise RuntimeError(f"no valid answer after {retries} tries: {last_err}")


def previous_labels(files) -> dict:
    """Labels already saved in these games_annotated.xlsx files, keyed by BGGId (complete rows only)."""
    done = {}
    for f in files:
        if not f.exists():
            continue
        try:
            ws = openpyxl.load_workbook(f, read_only=True).active
        except Exception as e:   # e.g. a file another job is replacing right now
            print(f"Could not read {f}: {e}", flush=True)
            continue
        rows = ws.iter_rows(values_only=True)
        header = list(next(rows))
        n = 0
        for row in rows:
            rec = dict(zip(header, row))
            labels = {k: rec.get(k) for k in LABELS}
            if rec.get("BGGId") is not None and all(v is not None for v in labels.values()):
                done[str(rec["BGGId"])] = {k: int(v) for k, v in labels.items()}
                n += 1
        if n:
            print(f"Reusing {n:,} labelled games from {f}", flush=True)
    return done


def shard_of(bgg_id, n: int) -> int:
    """Stable shard number for a game, so every run splits the games the same way."""
    try:
        return int(bgg_id) % n
    except (TypeError, ValueError):
        return sum(str(bgg_id).encode()) % n


def save(wb):
    tmp = OUTPUT.with_name(OUTPUT.stem + ".tmp.xlsx")
    wb.save(tmp)
    tmp.replace(OUTPUT) # write then rename, so stopping mid-save never corrupts the file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, help="annotate at most N games that still need labels")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt, do not call the model")
    ap.add_argument("--num-ctx", type=int, default=None,
                    help="context size in tokens (default 8192, or 32768 when thinking)")
    ap.add_argument("--think", choices=["on", "off", "low", "medium", "high"], default="off",
                    help="hidden step-by-step thinking (default off: ~4x faster; the short "
                         "per-metric reasons are still written)")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore labels already in games_annotated.xlsx and redo all games")
    ap.add_argument("--pause", type=float, default=1.0,
                    help="seconds to wait between games (default 1) so the laptop runs cooler")
    ap.add_argument("--save-every", type=int, default=25,
                    help="save games_annotated.xlsx every N games (default 25)")
    ap.add_argument("--input", default=str(INPUT),
                    help="spreadsheet to annotate (default: games_to_annotate.xlsx); needs the columns "
                         "BGGId, Name, description and the 5 label columns")
    ap.add_argument("--outdir", default=str(HERE),
                    help="folder to write games_annotated.xlsx in (default: next to this script)")
    ap.add_argument("--resume-from",
                    help="also reuse labels from every games_annotated.xlsx below this folder "
                         "(earlier runs and other shards of the same model)")
    ap.add_argument("--shard", default="0/1",
                    help="I/N: only do the games whose BGGId %% N == I, so N jobs can split the work")
    ap.add_argument("--workers", type=int, default=1,
                    help="games sent to the model at the same time (needs OLLAMA_NUM_PARALLEL >= this)")
    args = ap.parse_args()
    # off -> False, on -> True, low/medium/high -> that thinking level (if the model supports it)
    think = {"off": False, "on": True}.get(args.think, args.think)
    global NUM_CTX
    NUM_CTX = args.num_ctx or (8192 if think is False else 32768)
    global OUTPUT
    OUTPUT = Path(args.outdir) / "games_annotated.xlsx"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = map(int, args.shard.split("/"))

    wb = openpyxl.load_workbook(args.input)
    ws = wb.active
    header = [c.value for c in ws[1]]
    col = {name: header.index(name) + 1 for name in header}

    # Copy labels saved by earlier runs into the sheet, so those games are skipped.
    sources = [OUTPUT]
    if args.resume_from:
        sources += sorted(Path(args.resume_from).glob("**/games_annotated.xlsx"))
    done = {} if args.fresh or args.dry_run else previous_labels(dict.fromkeys(sources))
    todo = []
    for r in range(2, ws.max_row + 1):
        labels = done.get(str(ws.cell(r, col["BGGId"]).value))
        if labels:
            for k, v in labels.items():
                ws.cell(r, col[k]).value = v
        elif shard_of(ws.cell(r, col["BGGId"]).value, shard_n) == shard_i:
            todo.append(r)
    print(f"{ws.max_row - 1:,} games, {len(done):,} already labelled, "
          f"{len(todo):,} to do in shard {shard_i}/{shard_n}", flush=True)
    rows = todo[: args.limit]

    def prepare(r):
        name = ws.cell(r, col["Name"]).value or ""
        return name, clean(mask_name(ws.cell(r, col["description"]).value or "", name))

    if args.dry_run:
        for r in rows:
            for m in build_messages(prepare(r)[1]):
                print(f"--- {m['role']} ---\n{m['content']}\n")
        return

    jobs = [(r, *prepare(r)) for r in rows] # read the sheet here, not in the worker threads

    def work(r, name, desc):
        if not desc: # empty description: rated as unreadable, no model call
            return r, name, {"IsCoherent": 0, "ClearObjective": 0, "ClearWin": 0,
                             "MultipInteract": 0, "Confidence": 1}, None
        try:
            labels = annotate(args.model, desc, think)["labels"]
        except Exception as e: # bad answers, timeouts, lost connection: left empty, retried next run
            return r, name, None, e
        time.sleep(args.pause) # let the GPU cool down a little between games
        return r, name, labels, None

    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)

    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures = []
    try:
        futures = [pool.submit(work, *j) for j in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            r, name, labels, err = fut.result()
            if labels is None:
                print(f"[{n}/{len(rows)}] {name}: skipped ({err})", flush=True)
                continue
            for k, v in labels.items():
                ws.cell(r, col[k]).value = v
            print(f"[{n}/{len(rows)}] {name}: {labels}", flush=True)
            if n % args.save_every == 0:
                save(wb)
    finally:
        for f in futures:
            f.cancel()
        pool.shutdown(wait=False)
        save(wb)
        print(f"\nSaved {OUTPUT} (model: {args.model})", flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Stopped early; finished games are saved. Submit again to continue.", flush=True)
        sys.exit(130)