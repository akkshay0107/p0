"""Build the fresh deterministic vocabulary and its coverage audit."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from p0.paths import DEFAULT_PATHS
from p0.persistence import atomic_json_save

ROOT = DEFAULT_PATHS.repository_root
DEFAULT_DEX = ROOT / "data" / "champions_dex.json"
DEFAULT_VOCAB = ROOT / "data" / "vocab.json"
DEFAULT_COVERAGE = ROOT / "data" / "champions_coverage.json"

TABLES = (
    "species",
    "items",
    "abilities",
    "moves",
    "volatiles",
    "fields",
    "status",
    "side_conditions",
    "weathers",
    "trickroom",
    "categories",
    "types",
)
RESERVED_SEMANTICS = ("PAD", "UNKNOWN", "KNOWN_NONE", "OOV")
POKEMON_TYPES = (
    "Normal Fire Water Electric Grass Ice Fighting Poison Ground "
    "Flying Psychic Bug Rock Ghost Dragon Dark Steel Fairy"
).split()
# The checkpoint predates dex-based coverage. Keep its original sorted keys
# ahead of appended dex IDs. Volatiles include public counters such as Slow
# Start, even when Showdown stores the counter on the ability itself.
EFFECT_TABLES = {
    "effect": "volatiles",
    "field": "fields",
    "side_condition": "side_conditions",
    "weather": "weathers",
    "status": "status",
}
INITIAL_EFFECT_KEYS = {
    "volatiles": (
        "aftermath afteryou aquaring aromatherapy aromaveil attract autotomize baddreams "
        "banefulbunker battlebond beakblast bide bind burningbulwark burnup celebrate charge "
        "clamp commander confusion courtchange craftyshield cudchew curse custapberry dancer "
        "defensecurl destinybond disable disguise doomdesire dragoncheer dynamax eeriespell "
        "electricterrain electrify embargo emergencyexit encore endure fairylock fallen fallen1 "
        "fallen2 fallen3 fallen4 fallen5 feint ficklebeam firespin flashfire flinch flowerveil "
        "focusband focusenergy focuspunch followme foresight forewarn futuresight gastroacid "
        "glaiverush gmaxcentiferno gmaxchistrike gmaxoneblow gmaxrapidflow gmaxsandblast "
        "gravity grudge guarddog guardsplit gulpmissile hadronengine healbell healblock healer "
        "helpinghand hydration hyperspacefury hyperspacehole iceface illusion immunity imprison "
        "infestation ingrain innardsout insomnia instruct ironbarbs kingsshield laserfocus "
        "leechseed leppaberry lightningrod limber lingeringaroma liquidooze lockedmove lockon "
        "magiccoat magmastorm magnetrise magnitude matblock maxguard mimic mimicry mindreader "
        "minimize miracleeye mist mistyterrain mummy mustrecharge nightmare noretreat oblivious "
        "obstruct octolock orichalcumpulse owntempo partiallytrapped pastelveil perish0 perish1 "
        "perish2 perish3 phantomforce poltergeist powder powerconstruct powershift powersplit "
        "powertrick protect protectivepads protosynthesis protosynthesisatk protosynthesisdef "
        "protosynthesisspa protosynthesisspd protosynthesisspe psychicterrain pursuit "
        "quarkdrive quarkdriveatk quarkdrivedef quarkdrivespa quarkdrivespd quarkdrivespe quash "
        "quickclaw quickdraw quickguard rage ragepowder reflect ripen roost roughskin safeguard "
        "safetygoggles saltcure sandtomb screencleaner shadowforce shedskin silktrap sketch "
        "skillswap skydrop slowstart smackdown snaptrap snatch sparklingaria speedswap "
        "spikyshield spite spotlight stickyhold stickyweb stockpile stockpile1 stockpile2 "
        "stockpile3 stormdrain struggle substitute suctioncups supremeoverlord sweetveil "
        "symbiosis synchronize syrupbomb tarshot taunt telekinesis telepathy terashell "
        "terashift thermalexchange throatchop thundercage tidyup torment toxicdebris trapped "
        "trick typeadd typechange uproar vitalspirit wanderingspirit waterbubble waterveil "
        "whirlpool wideguard wimpout wrap yawn zerotohero"
    ).split(),
    "fields": (
        "electricterrain fairylock grassyterrain gravity healblock magicroom mistyterrain "
        "mudsport mudspot neutralizinggas psychicterrain trickroom watersport wonderroom"
    ).split(),
    "side_conditions": (
        "auroraveil craftyshield firepledge gmaxcannonade gmaxsteelsurge gmaxvinelash "
        "gmaxvolcalith gmaxwildfire grasspledge lightscreen luckychant matblock mist quickguard "
        "reflect safeguard spikes stealthrock stickyweb tailwind toxicspikes waterpledge "
        "wideguard"
    ).split(),
    "weathers": (
        "deltastream desolateland hail primordialsea raindance sandstorm snowscape sunnyday"
    ).split(),
    "status": "brn fnt frz par psn slp tox".split(),
}
NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def normalize(value: str) -> str:
    """Normalize a string by lowercasing and stripping non-alphanumeric characters."""
    return NORMALIZE_RE.sub("", value.lower())


def append_keys(table: dict[str, int], keys: set[str]) -> None:
    """Add new semantic keys to a vocabulary table."""
    next_id = max(table.values(), default=0) + 1
    for key in sorted(keys):
        if key not in table:
            table[key] = next_id
            next_id += 1


def build(
    dex_path: Path,
    vocab_path: Path,
    coverage_path: Path | None = None,
) -> dict[str, Any]:
    """
    Build the vocab mapping, checking for schema and dataset coverage.

    Arguments:
        dex_path: Champions data file containing legal content and protocol IDs.
        vocab_path: Destination for the atomically written vocabulary.
        coverage_path: Optional destination for the coverage audit JSON.

    Returns:
        The generated coverage audit.
    """
    dex = json.loads(dex_path.read_text(encoding="utf-8"))
    vocab: dict[str, dict[str, int]] = {table: {} for table in TABLES}

    legal = dex.get("legality", {})
    for table in ("species", "items", "abilities", "moves"):
        append_keys(vocab[table], {normalize(identifier) for identifier in legal.get(table, [])})
    for table, keys in INITIAL_EFFECT_KEYS.items():
        append_keys(vocab[table], set(keys))
    append_keys(vocab["trickroom"], {"trickroom"})
    append_keys(vocab["categories"], {"physical", "special", "status"})
    append_keys(vocab["types"], {normalize(entry) for entry in POKEMON_TYPES})

    legal_effects = dex.get("legalProtocolEffects", {})
    for family, identifiers in legal_effects.items():
        table = EFFECT_TABLES.get(family)
        if table is None:
            raise ValueError(f"Unknown legal protocol-effect namespace: {family}")
        append_keys(vocab[table], {normalize(value) for value in identifiers})

    reserved = {normalize(value) for value in RESERVED_SEMANTICS}
    for table, values in vocab.items():
        if any(not isinstance(index, int) or index <= 0 for index in values.values()):
            raise ValueError(f"Vocabulary table {table!r} contains a non-positive embedding ID")
        reserved_collisions = sorted(values.keys() & reserved)
        if reserved_collisions:
            raise ValueError(
                f"Vocabulary table {table!r} collides with reserved semantics: {reserved_collisions}"
            )

    missing_content: dict[str, list[str]] = {}
    for table in ("species", "items", "abilities", "moves", "natures"):
        dumped = {normalize(entry.get("id", entry.get("name", ""))) for entry in dex[table]}
        missing = sorted(set(legal.get(table, [])) - dumped)
        if missing:
            missing_content[table] = missing

    known_protocol_ids = {
        identifier for table in EFFECT_TABLES.values() for identifier in vocab[table]
    }

    protocol_ids = {normalize(value) for value in dex.get("protocolEffects", [])}
    coverage = {
        "missingLegalContent": missing_content,
        # Legal effects were assigned to a known namespace above and added to its table.
        "unmappedLegalEffects": [],
        "unsupportedNonlegalEffects": sorted(
            f"condition:{value}" for value in protocol_ids - known_protocol_ids
        ),
        "vocabularyTables": {name: len(values) for name, values in sorted(vocab.items())},
    }
    if missing_content:
        raise ValueError(f"Champions coverage audit failed: missing={missing_content}")

    atomic_json_save(vocab_path, vocab)
    if coverage_path is not None:
        atomic_json_save(coverage_path, coverage)
    return coverage


def main(argv: list[str] | None = None) -> int:
    """Build vocab CLI entrypoint."""
    argparse.ArgumentParser().parse_args(argv)

    build(DEFAULT_DEX, DEFAULT_VOCAB, DEFAULT_COVERAGE)

    print(
        json.dumps(
            {"vocab": str(DEFAULT_VOCAB), "coverage": str(DEFAULT_COVERAGE)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
