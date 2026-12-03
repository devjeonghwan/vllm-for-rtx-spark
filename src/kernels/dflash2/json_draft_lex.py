"""Byte transitions for JSON draft proposals. Target schema enforcement stays in XGrammar."""
from enum import IntEnum

import numpy as np


class State(IntEnum):
    VALUE = 0
    FIRST_KEY = 1
    FIRST_ELEMENT = 2
    AFTER_COMMA = 3
    AFTER_VALUE = 4
    AFTER_KEY = 5
    AFTER_STRING = 6
    VALUE_STRING = 7
    KEY_STRING = 8
    AMBIGUOUS_STRING = 9
    ESC_VALUE = 10
    ESC_KEY = 11
    ESC_AMBIGUOUS = 12
    NUMBER = 13
    TR = 14
    TRU = 15
    TRUE = 16
    FA = 17
    FAL = 18
    FALS = 19
    FALSE = 20
    NU = 21
    NUL = 22
    NULL = 23


def byte_transitions():
    s = State
    # A token may end partway through a literal, string or escape. The rough
    # recognizer deliberately permits broad numbers and Unicode escapes.
    transitions = np.full((len(s) + 1, 256), -1, dtype=np.int8)
    whitespace = list(b" \r\n\t")
    for state in (s.VALUE, s.FIRST_KEY, s.FIRST_ELEMENT, s.AFTER_COMMA,
                  s.AFTER_VALUE, s.AFTER_KEY, s.AFTER_STRING):
        transitions[state, whitespace] = state
    for state in (s.VALUE, s.FIRST_ELEMENT, s.AFTER_COMMA):
        transitions[state, ord("{")] = s.FIRST_KEY
        transitions[state, ord("[")] = s.FIRST_ELEMENT
        transitions[state, ord('"')] = s.AMBIGUOUS_STRING if state == s.AFTER_COMMA else s.VALUE_STRING
        transitions[state, list(b"-0123456789")] = s.NUMBER
        for first, dest in (("t", s.TR), ("f", s.FA), ("n", s.NU)):
            transitions[state, ord(first)] = dest
    transitions[s.FIRST_KEY, ord('"')] = s.KEY_STRING
    transitions[s.FIRST_KEY, ord("}")] = s.AFTER_VALUE
    transitions[s.FIRST_ELEMENT, ord("]")] = s.AFTER_VALUE
    for state in (s.AFTER_VALUE, s.AFTER_STRING, s.NUMBER):
        transitions[state, list(b"]}")] = s.AFTER_VALUE
        transitions[state, ord(",")] = s.AFTER_COMMA
    transitions[s.NUMBER, whitespace] = s.AFTER_VALUE
    transitions[s.NUMBER, list(b"+-.0123456789Ee")] = s.NUMBER
    for state in (s.AFTER_KEY, s.AFTER_STRING):
        transitions[state, ord(":")] = s.VALUE
    for value, escaped, closed in (
            (s.VALUE_STRING, s.ESC_VALUE, s.AFTER_VALUE),
            (s.KEY_STRING, s.ESC_KEY, s.AFTER_KEY),
            (s.AMBIGUOUS_STRING, s.ESC_AMBIGUOUS, s.AFTER_STRING)):
        transitions[value, 32:] = value
        transitions[value, ord('"')] = closed
        transitions[value, ord("\\")] = escaped
        transitions[escaped, list(b'"\\/bfnrtu')] = value
    for start, tail in ((s.TR, b"rue"), (s.FA, b"alse"), (s.NU, b"ull")):
        for i, byte in enumerate(tail):
            transitions[start+i, byte] = s.AFTER_VALUE if i+1 == len(tail) else start+i+1
    return transitions


def token_transitions(vocabulary, special_ids=()):
    transitions = byte_transitions()
    states = len(State)
    table = np.broadcast_to(np.arange(states, dtype=np.int8), (len(vocabulary), states)).copy()
    # Each byte of each token is visited once for all initial states. -1 indexes
    # the sink row, which stays -1 for every following byte.
    grouped = {}
    for token, value in enumerate(vocabulary):
        grouped.setdefault(len(value), []).append(token)
    for length, tokens in grouped.items():
        if length == 0:
            continue
        ids = np.array(tokens)
        data = np.frombuffer(b"".join(vocabulary[i] for i in ids), dtype=np.uint8).reshape(len(ids), length)
        active = table[ids]
        for pos in range(length):
            active = transitions[active, data[:, pos, None]]
        table[ids] = active
    if special_ids:
        table[list(special_ids)] = np.arange(states, dtype=np.int8)
    return table
