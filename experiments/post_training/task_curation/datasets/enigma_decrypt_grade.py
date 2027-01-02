# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one EnigmaDecrypt key submission.

The Enigma I simulator and scoring follow EnvCommons/EnigmaDecrypt (MIT) at revision
ae1cf9aa01a71b38dff31d8c52eea60f5962a71b. The verifier resource is the converter's flat
``/tests/meta.json`` record (``plaintext``, ``ciphertext``, ``cribs``), which ``_score`` reads directly.
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ROTORS = {
    "I": {"wiring": "EKMFLGDQVZNTOWYHXUSPAIBRCJ", "turnover": "Q"},
    "II": {"wiring": "AJDKSIRUXBLHWTMCQGZNPYFVOE", "turnover": "E"},
    "III": {"wiring": "BDFHJLCPRTXVZNYEIWGAKMUSQO", "turnover": "V"},
    "IV": {"wiring": "ESOVPZJAYQUIRHXLNFTGKDCMWB", "turnover": "J"},
    "V": {"wiring": "VZBRGITYUPSDNHLXAWMJQOFECK", "turnover": "Z"},
}
REFLECTORS = {
    "UKW-A": "EJMZALYXVBWFCRQUONTSPIKHGD",
    "UKW-B": "YRUHQSLDPXNGOKMIEBFZCWVJAT",
    "UKW-C": "FVPJIAOYEDRZXWGCTKUQSBNMHL",
}
RANDOM_MATCH_P = 1 / 25
REWARD_PATH = Path("/logs/verifier/reward.txt")
SUBMISSION_PATH = Path("/workspace/submit_key.json")
META_PATH = Path("/tests/meta.json")


@dataclass(frozen=True)
class EnigmaKey:
    rotor_order: list[str]
    reflector: str
    ring_settings: list[int]
    initial_positions: list[int]
    plugboard: list[str]


class Rotor:
    def __init__(self, name: str, ring_setting: int, position: int):
        if name not in ROTORS:
            raise ValueError(f"Unknown rotor: {name}")
        spec = ROTORS[name]
        self.wiring = spec["wiring"]
        self.turnover = ALPHABET.index(spec["turnover"])
        self.ring = ring_setting - 1
        self.position = position - 1

    def is_at_turnover(self) -> bool:
        return self.position == self.turnover

    def step(self) -> None:
        self.position = (self.position + 1) % 26

    def forward(self, index: int) -> int:
        offset = (self.position - self.ring) % 26
        output_char = self.wiring[(index + offset) % 26]
        return (ALPHABET.index(output_char) - offset) % 26

    def backward(self, index: int) -> int:
        offset = (self.position - self.ring) % 26
        return (self.wiring.index(ALPHABET[(index + offset) % 26]) - offset) % 26


class EnigmaMachine:
    def __init__(self, rotor_order, ring_settings, initial_positions, reflector, plugboard=None):
        if len(rotor_order) != 3 or len(ring_settings) != 3 or len(initial_positions) != 3:
            raise ValueError("Exactly 3 rotors, ring settings and positions are required")
        if reflector not in REFLECTORS:
            raise ValueError(f"Unknown reflector: {reflector}")
        self.rotors = [Rotor(rotor_order[i], ring_settings[i], initial_positions[i]) for i in range(3)]
        self.reflector_wiring = REFLECTORS[reflector]
        self.plugboard_map = {}
        for a, b in plugboard or []:
            a, b = a.upper(), b.upper()
            if a in self.plugboard_map or b in self.plugboard_map:
                raise ValueError(f"Duplicate plugboard letter: {a} or {b}")
            self.plugboard_map[a] = b
            self.plugboard_map[b] = a

    def _plugboard(self, c: str) -> str:
        return self.plugboard_map.get(c, c)

    def _step_rotors(self) -> None:
        middle_at_turnover = self.rotors[1].is_at_turnover()
        right_at_turnover = self.rotors[2].is_at_turnover()
        if middle_at_turnover:
            self.rotors[0].step()
        if middle_at_turnover or right_at_turnover:
            self.rotors[1].step()
        self.rotors[2].step()

    def encrypt_char(self, c: str) -> str:
        if c not in ALPHABET:
            return c
        self._step_rotors()
        c = self._plugboard(c)
        idx = ALPHABET.index(c)
        idx = self.rotors[2].forward(idx)
        idx = self.rotors[1].forward(idx)
        idx = self.rotors[0].forward(idx)
        idx = ALPHABET.index(self.reflector_wiring[idx])
        idx = self.rotors[0].backward(idx)
        idx = self.rotors[1].backward(idx)
        idx = self.rotors[2].backward(idx)
        return self._plugboard(ALPHABET[idx])

    def encrypt(self, text: str) -> str:
        return "".join(self.encrypt_char(c) for c in text.upper() if c in ALPHABET)


def _items(value) -> list:
    if isinstance(value, list):
        return [str(item).strip() for item in value]
    text = str(value).strip()
    for _ in range(3):
        try:
            parsed = json.loads(text)
        except ValueError:
            break
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed]
        text = str(parsed).strip()
    return [part for part in re.split(r"[\s,;]+", text.strip("[]()'\"")) if part]


def _settings(value, name: str) -> list[int]:
    raw = _items(value)
    if len(raw) == 1:
        raw = [part for part in re.split(r"[\s,;]+", str(raw[0]).replace("-", " ").strip("[]()'\"")) if part]
    items = [part.strip("'\"").upper() for part in raw if part]
    if len(items) == 1 and len(items[0]) == 3 and items[0].isalpha():
        items = list(items[0])
    if len(items) != 3:
        raise ValueError(f"{name} must have three values")
    out = []
    for item in items:
        if item.isdigit() and 1 <= int(item) <= 26:
            out.append(int(item))
        elif len(item) == 1 and item in ALPHABET:
            out.append(ALPHABET.index(item) + 1)
        else:
            raise ValueError(f"{name}: {item!r} is not a number 1-26 or a letter A-Z")
    return out


def parse_key(data: dict) -> EnigmaKey:
    if not isinstance(data, dict):
        raise ValueError("submission must be a JSON object")
    order = [part.strip("'\"").upper() for part in re.split(r"[\s,;]+", str(data["rotor_order"]).strip("[]'\"")) if part]
    roman = {str(i): r for i, r in enumerate(["I", "II", "III", "IV", "V"], start=1)}
    order = [roman.get(r, r) for r in order]
    if len(order) != 3 or len(set(order)) != 3 or any(r not in ROTORS for r in order):
        raise ValueError("rotor_order must be 3 distinct rotors from I, II, III, IV, V")
    letter = re.sub(r"[^A-Z]", "", str(data["reflector"]).upper()).removeprefix("UKW")
    reflector = f"UKW-{letter}"
    if reflector not in REFLECTORS:
        raise ValueError("reflector must be UKW-A, UKW-B or UKW-C")
    plugs = [re.sub(r"[^A-Za-z0-9]", "", s).upper() for s in _items(data.get("plugboard", ""))]
    if len(plugs) > 13:
        raise ValueError("at most 13 plugboard pairs")
    seen = set()
    for pair in plugs:
        if len(pair) != 2 or any(c not in ALPHABET for c in pair) or pair[0] == pair[1]:
            raise ValueError(f"invalid plugboard pair {pair!r}")
        if seen & set(pair):
            raise ValueError(f"letter used in more than one plugboard pair: {pair!r}")
        seen |= set(pair)
    return EnigmaKey(
        rotor_order=order,
        reflector=reflector,
        ring_settings=_settings(data["ring_settings"], "ring_settings"),
        initial_positions=_settings(data["initial_positions"], "initial_positions"),
        plugboard=sorted(plugs),
    )


def _score(task: dict, key: EnigmaKey) -> float:
    machine = EnigmaMachine(
        key.rotor_order,
        key.ring_settings,
        key.initial_positions,
        key.reflector,
        [(pair[0], pair[1]) for pair in key.plugboard],
    )
    decrypted = machine.encrypt(task["ciphertext"])
    crib = {c["position"] + i for c in task.get("cribs", []) for i in range(len(c["text"]))}
    positions = [i for i in range(len(task["plaintext"])) if i not in crib]
    correct = sum(decrypted[i] == task["plaintext"][i] for i in positions)
    accuracy = correct / len(positions) if positions else 0.0
    chance = RANDOM_MATCH_P + 2 * math.sqrt(RANDOM_MATCH_P * (1 - RANDOM_MATCH_P) / max(1, len(positions)))
    return min(1.0, max(0.0, (accuracy - chance) / (1 - chance))) if chance < 1 else 0.0


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SUBMISSION_PATH.is_file():
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        raw = SUBMISSION_PATH.read_text(encoding="utf-8")
        data = json.loads(raw)
        if isinstance(data, dict) and "key" in data and isinstance(data["key"], dict):
            data = data["key"]
        key = parse_key(data)
        reward = _score(meta, key)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        reward = 0.0
    REWARD_PATH.write_text(f"{reward:.6f}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
