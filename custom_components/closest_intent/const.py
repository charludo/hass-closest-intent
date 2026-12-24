"""
Constants for the closest-intent custom component.
"""

import json
import os

DOMAIN = "closest_intent"


def _read_version() -> str:
    try:
        manifest_path = os.path.join(os.path.dirname(__file__), "manifest.json")
        with open(manifest_path, encoding="utf-8") as f:
            return json.load(f).get("version", "unknown")
    except Exception:
        return "unknown"


VERSION = _read_version()

CONF_THRESHOLD = "threshold"
CONF_SLOT_THRESHOLD = "slot_threshold"
CONF_EXPANSION_CAP = "expansion_cap"
CONF_DENYLIST = "denylist"
CONF_INCLUDE_BUILTINS = "include_builtins"
CONF_BUILTIN_ALLOWLIST = "builtin_allowlist"
CONF_SLOT_EXTRACTION = "slot_extraction"
CONF_FALLBACK_AGENT = "fallback_agent"
CONF_STARTUP_SELF_CHECK = "startup_self_check"
CONF_STT_CANDIDATE_SEPARATOR = "stt_candidate_separator"

DEFAULT_THRESHOLD = 70
DEFAULT_EXPANSION_CAP = 16
DEFAULT_INCLUDE_BUILTINS = False
DEFAULT_SLOT_EXTRACTION = True
DEFAULT_STARTUP_SELF_CHECK = True
# Fallback conversation agent, used only when hassil errors or returns no
# intent match. The canonical sentence itself always goes to hassil first.
# Be careful not to create a loop...
DEFAULT_FALLBACK_AGENT = "conversation.home_assistant"

# Stash keys in `hass.data[DOMAIN]`.
KEY_CONVERSATION_INTENTS = "_conversation_intents"
KEY_CONVERSATION_LISTS = "_conversation_lists"
KEY_CONVERSATION_EXPANSION_RULES = "_conversation_expansion_rules"
KEY_AGENT_INSTANCES = "_agent_instances"

SERVICE_DUMP_CANDIDATES = "dump_candidates"
SERVICE_PARSE = "parse_sentence"

# Hard ceiling on candidates kept per intent after pattern expansion.
PER_INTENT_CANDIDATE_CAP = 256

# Marker substituted in for `{slot}` placeholders during pattern expansion.
# Matched as a wildcard during scoring; mined out for slot extraction.
SLOT_WILDCARD = "\x00slot\x00"

CONF_FOLLOW_UP_TIMEOUT = "follow_up_timeout"
CONF_WORDS = "words"
CONF_ANSWER_SETS = "answer_sets"
CONF_ANSWERS = "answers"
CONF_CONFIRM_BELOW = "confirm_below"
CONF_CONFIRM = "confirm"
CONF_CONTINUATION = "continuation"
CONF_CONTINUATIONS = "continuations"
CONF_ESCAPE_SCORE = "escape_score"

DEFAULT_FOLLOW_UP_TIMEOUT = 12.0

SERVICE_EXPECT = "expect"
SERVICE_CLEAR = "clear"

EVENT_EXPECTATION = "closest_intent_expectation"
EVENT_FOLLOW_UP = "closest_intent_follow_up"
