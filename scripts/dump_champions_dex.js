#!/usr/bin/env node

// Emit the authoritative Champions content used by the pinned Showdown checkout.
// The output contains normalized JSON-safe fields rather than simulator runtime
// objects. Run this command from the repository root: node scripts/dump_champions_dex.js

const fs = require("node:fs");
const path = require("node:path");

const showdownRoot = path.resolve(__dirname, "..", "pokemon-showdown");
const { Dex } = require(path.join(showdownRoot, "dist", "sim", "dex"));
const { TeamValidator } = require(
  path.join(showdownRoot, "dist", "sim", "team-validator"),
);
const { toID } = Dex;

const [selectedId, showdownCommit, checkOnly] = process.argv.slice(2);
if (!selectedId || !showdownCommit) throw new Error("Pass a format ID and checkout revision");
const battleFormat = selectedId.replace(/bo3$/, "");
const bo3Format = `${battleFormat}bo3`;
const FORMAT_IDS = [battleFormat, bo3Format];
const selected = Dex.formats.get(battleFormat);
if (selected.exists !== true || selected.mod !== "champions") {
  throw new Error(`Unsupported Champions format: ${selectedId}`);
}
const companion = Dex.formats.get(bo3Format);
if (companion.exists !== true || companion.mod !== selected.mod) {
  throw new Error(`Missing companion format: ${bo3Format}`);
}
if (checkOnly === "--check") process.exit(0);

function sortedObject(value) {
  if (Array.isArray(value)) return value.map(sortedObject);
  if (!value || typeof value !== "object") return value;
  return Object.fromEntries(
    Object.keys(value)
      .sort()
      .map((key) => [key, sortedObject(value[key])]),
  );
}

function pick(value, fields) {
  const result = {};
  for (const field of fields) {
    if (value[field] !== undefined) result[field] = value[field];
  }
  return sortedObject(result);
}

function normalizedSpecies(species) {
  return pick(species, [
    "id",
    "name",
    "num",
    "gen",
    "isNonstandard",
    "tier",
    "doublesTier",
    "baseSpecies",
    "forme",
    "baseForme",
    "formeOrder",
    "otherFormes",
    "battleOnly",
    "changesFrom",
    "requiredItem",
    "requiredItems",
    "abilities",
    "types",
    "addedType",
    "baseStats",
    "bst",
    "weightkg",
    "heightm",
    "gender",
    "genderRatio",
    "isMega",
    "isPrimal",
  ]);
}

const MOVE_DATA_FIELDS = [
  "id",
  "name",
  "num",
  "gen",
  "isNonstandard",
  "type",
  "target",
  "basePower",
  "accuracy",
  "priority",
  "category",
  "pp",
  "noPPBoosts",
  "flags",
  "spreadHit",
  "selfSwitch",
  "volatileStatus",
  "status",
  "secondary",
  "secondaries",
  "boosts",
  "self",
  "heal",
  "drain",
  "recoil",
  "damage",
  "multihit",
  "critRatio",
  "defensiveCategory",
  "forceSwitch",
  "ignoreAbility",
  "ignoreDefensive",
  "ignoreEvasion",
  "ignoreImmunity",
  "isFutureMove",
  "isMax",
  "isZ",
  "maxMove",
  "zMove",
  "breaksProtect",
  "overrideOffensivePokemon",
  "overrideDefensiveStat",
  "pseudoWeather",
  "selfBoost",
  "selfdestruct",
  "sideCondition",
  "slotCondition",
  "sleepUsable",
  "stallingMove",
  "stealsBoosts",
  "terrain",
  "thawsTarget",
  "weather",
];
function normalizedMove(move) {
  const result = pick(move, MOVE_DATA_FIELDS);
  // Preserve the resource schema by omitting inactive mechanics flags.
  if (!move.isZ) delete result.isZ;
  if (!move.isMax) delete result.isMax;
  if (!move.noPPBoosts) delete result.noPPBoosts;
  return result;
}

function normalizedItem(item) {
  const result = pick(item, [
    "id",
    "name",
    "num",
    "gen",
    "isNonstandard",
    "desc",
    "shortDesc",
    "fling",
    "megaStone",
    "megaEvolves",
    "onPlate",
    "onDrive",
  ]);
  result.mechanicTags = Object.keys(item)
    .filter((key) => key.startsWith("on"))
    .sort();
  return result;
}

function normalizedAbility(ability) {
  const result = pick(ability, [
    "id",
    "name",
    "num",
    "gen",
    "isNonstandard",
    "desc",
    "shortDesc",
  ]);
  result.mechanicTags = Object.keys(ability)
    .filter((key) => key.startsWith("on"))
    .sort();
  return result;
}

function normalizedNature(nature) {
  return pick(nature, ["name", "id", "plus", "minus"]);
}

function useful(entries, normalizer) {
  return entries
    .filter((entry) => entry.exists !== false)
    .map(normalizer)
    .filter((entry) => entry.id || entry.name)
    .sort((a, b) =>
      String(a.id || a.name).localeCompare(String(b.id || b.name)),
    );
}

const dex = Dex.mod(selected.mod);
const validator = new TeamValidator(FORMAT_IDS[0]);
const formats = Object.fromEntries(
  FORMAT_IDS.map((id) => {
    const format = Dex.formats.get(id);
    const metadata = pick(format, [
      "id",
      "name",
      "mod",
      "gameType",
      "ruleset",
      "banlist",
      "restricted",
      "bestOfDefault",
    ]);
    metadata.resolvedRules = [
      ...Dex.formats.getRuleTable(format).keys(),
    ].sort();
    return [id, metadata];
  }),
);

const dummySet = {
  name: "Coverage audit",
  species: "Pikachu",
  ability: "Static",
  item: "",
  moves: ["Protect"],
  nature: "Serious",
};
const passes = (problem) => !problem;
const allowedMoves = dex.moves
  .all()
  .filter(
    (move) =>
      move.exists !== false && passes(validator.checkMove(dummySet, move, {})),
  );
const legalItems = dex.items
  .all()
  .filter(
    (item) =>
      item.exists !== false && passes(validator.checkItem(dummySet, item, {})),
  );
const legalItemNames = new Set(legalItems.map((item) => item.name));
const legalSpecies = dex.species.all().filter((species) => {
  if (species.exists === false) return false;
  if (!species.battleOnly) {
    const set = { ...dummySet, name: species.name, species: species.name };
    return passes(validator.checkSpecies(set, species, species, {}));
  }

  // A battle-only forme needs a legal source and any required transformation item.
  if (
    species.requiredItems &&
    !species.requiredItems.some((item) => legalItemNames.has(item))
  )
    return false;
  return [species.battleOnly].flat().some((name) => {
    const base = dex.species.get(name);
    const set = { ...dummySet, name, species: name };
    return (
      base.exists !== false &&
      passes(validator.checkSpecies(set, base, base, {})) &&
      passes(validator.checkSpecies(set, base, species, {}))
    );
  });
});
const legalNatures = dex.natures
  .all()
  .filter(
    (nature) =>
      nature.exists !== false &&
      passes(validator.checkNature(dummySet, nature, {})),
  );
const learnsets = {};
const reachableMoveIds = new Set(["struggle", "recharge"]);
const reachableAbilityIds = new Set();
const battleOnlyAbilityIds = new Set();
for (const species of legalSpecies) {
  let movePool;
  try {
    movePool = dex.species.getMovePool(species.id);
  } catch {
    movePool = dex.species.getMovePool(toID(species.baseSpecies));
  }
  learnsets[species.id] = [...movePool].sort();
  for (const move of movePool) reachableMoveIds.add(move);
  const abilityIds = species.battleOnly
    ? battleOnlyAbilityIds
    : reachableAbilityIds;
  for (const ability of Object.values(species.abilities))
    abilityIds.add(toID(ability));
}
const legalMoves = allowedMoves.filter((move) => reachableMoveIds.has(move.id));
// A move can give its target a fixed ability that no legal species has, such as
// Simple Beam giving Simple. Read the ability from the move's own handlers.
const SET_ABILITY_RE = /setAbility\(\s*['"]([a-z0-9]+)['"]/gi;
for (const move of legalMoves) {
  for (const handler of Object.values(move)) {
    if (typeof handler !== "function") continue;
    for (const match of handler.toString().matchAll(SET_ABILITY_RE))
      reachableAbilityIds.add(toID(match[1]));
  }
}
// Showdown validates starting sets. Legal battle-only formes can gain other abilities.
const legalAbilities = dex.abilities
  .all()
  .filter(
    (ability) =>
      ability.exists !== false &&
      (battleOnlyAbilityIds.has(ability.id) ||
        (reachableAbilityIds.has(ability.id) &&
          passes(validator.checkAbility(dummySet, ability, {})))),
  );
const legality = {
  species: legalSpecies.map((entry) => entry.id).sort(),
  moves: legalMoves.map((entry) => entry.id).sort(),
  items: legalItems.map((entry) => entry.id).sort(),
  abilities: legalAbilities.map((entry) => entry.id).sort(),
  natures: legalNatures.map((entry) => entry.id).sort(),
};

const transformations = dex.species
  .all()
  .filter(
    (species) =>
      species.isMega ||
      species.isPrimal ||
      species.battleOnly ||
      species.changesFrom,
  )
  .map((species) =>
    pick(species, [
      "id",
      "baseSpecies",
      "battleOnly",
      "changesFrom",
      "requiredItem",
      "requiredItems",
      "isMega",
      "isPrimal",
    ]),
  )
  .sort((a, b) => a.id.localeCompare(b.id));

const protocolEffectIds = [
  ...new Set([
    ...Object.keys(dex.data.Conditions),
    ...dex.moves
      .all()
      .filter((move) => move.condition)
      .map((move) => move.id),
    ...dex.items
      .all()
      .filter((item) => item.condition)
      .map((item) => item.id),
    ...dex.abilities
      .all()
      .filter((ability) => ability.condition)
      .map((ability) => ability.id),
  ]),
].sort();

const effectKeys = {
  volatileStatus: "effect",
  status: "status",
  sideCondition: "side_condition",
  weather: "weather",
  terrain: "field",
  pseudoWeather: "field",
};
const legalProtocolEffects = Object.fromEntries(
  ["effect", "status", "side_condition", "weather", "field"].map((family) => [
    family,
    new Set(),
  ]),
);
function collectEffectRefs(value, seen = new Set()) {
  if (
    !value ||
    (typeof value !== "object" && typeof value !== "function") ||
    seen.has(value)
  )
    return;
  seen.add(value);
  for (const [key, child] of Object.entries(value)) {
    const family = effectKeys[key];
    if (family && typeof child === "string")
      legalProtocolEffects[family].add(toID(child));
    if (child && typeof child === "object") collectEffectRefs(child, seen);
  }
  for (const fn of Object.values(value).filter(
    (child) => typeof child === "function",
  )) {
    const source = Function.prototype.toString.call(fn);
    const patterns = [
      ["effect", /addVolatile\(['"]([^'"]+)/g],
      // Slow Start announces an ability counter without calling addVolatile.
      ["effect", /add\(\s*['"]-start['"],\s*\w+,\s*['"]ability: ([^'"]+)['"]/g],
      // A move can announce a one-turn or one-move effect without adding a volatile (Instruct).
      [
        "effect",
        /add\(\s*['"]-(?:singleturn|singlemove)['"],\s*\w+,\s*['"](?:move: )?([^'"]+)/g,
      ],
      ["side_condition", /addSideCondition\(['"]([^'"]+)/g],
      ["weather", /setWeather\(['"]([^'"]+)/g],
      ["field", /(?:setTerrain|addPseudoWeather)\(['"]([^'"]+)/g],
      ["status", /(?:setStatus|trySetStatus)\(['"]([^'"]+)/g],
    ];
    for (const [family, pattern] of patterns) {
      for (const match of source.matchAll(pattern))
        legalProtocolEffects[family].add(toID(match[1]));
    }
  }
}
for (const entry of [...legalMoves, ...legalItems, ...legalAbilities])
  collectEffectRefs(entry);
const serializedLegalEffects = Object.fromEntries(
  Object.entries(legalProtocolEffects).map(([family, values]) => [
    family,
    [...values].sort(),
  ]),
);

const output = {
  source: {
    repository: "https://github.com/smogon/pokemon-showdown",
    commit: showdownCommit,
    mod: dex.currentMod,
    generation: dex.gen,
    battleFormat,
    bo3Format,
    moveFields: MOVE_DATA_FIELDS,
    formats,
  },
  species: useful(dex.species.all(), normalizedSpecies),
  moves: useful(dex.moves.all(), normalizedMove),
  items: useful(dex.items.all(), normalizedItem),
  abilities: useful(dex.abilities.all(), normalizedAbility),
  natures: useful(dex.natures.all(), normalizedNature),
  legality,
  learnsets,
  transformations,
  protocolEffects: protocolEffectIds,
  legalProtocolEffects: serializedLegalEffects,
};

const serialized = `${JSON.stringify(sortedObject(output), null, 2)}\n`;
const outputPath = path.resolve(__dirname, "..", "data", "champions_dex.json");
fs.writeFileSync(outputPath, serialized, "utf8");

console.log(
  JSON.stringify(
    {
      output: path.relative(process.cwd(), outputPath),
      counts: Object.fromEntries(
        Object.entries(output)
          .filter(([, value]) => Array.isArray(value))
          .map(([key, value]) => [key, value.length]),
      ),
    },
    null,
    2,
  ),
);

// Stress inputs use each sendable form's learnset and validator-approved choices.
const stressSpecies = [];
const legalMoveIds = new Set(legality.moves);
const legalAbilityIds = new Set(legality.abilities);
for (const species of legalSpecies) {
  if (species.battleOnly) continue;
  const moves = learnsets[species.id].filter((id) => legalMoveIds.has(id));
  const abilities = [...new Set(Object.values(species.abilities))]
    .filter((name) => legalAbilityIds.has(toID(name)))
    .sort();
  const items = legalItems.filter(
    (item) =>
      (!species.requiredItem || species.requiredItem === item.name) &&
      (!species.requiredItems || species.requiredItems.includes(item.name)),
  );
  if (!moves.length || !abilities.length || !items.length) continue;
  const set = {
    species: species.name,
    nature: "Serious",
    level: 50,
    evs: { hp: 1 },
    moves: [moves[0]],
    ability: abilities[0],
    item: items[0].name,
  };
  const valid = (changes) => {
    const candidate = {
      ...set,
      ...changes,
      evs: { ...set.evs },
      moves: [...(changes.moves || set.moves)],
    };
    // Showdown rewrites some sets to another forme, such as Battle Bond Greninja.
    return !validator.validateSet(candidate, {}) && toID(candidate.species) === species.id;
  };
  const validAbilities = abilities.filter((ability) => valid({ ability }));
  if (!validAbilities.length) continue;
  set.ability = validAbilities[0];
  const validMoves = moves.filter((id) => valid({ moves: [id] }));
  if (!validMoves.length) continue;
  set.moves = [validMoves[0]];
  const validItems = items
    .filter((item) => valid({ item: item.name }))
    .map((item) => item.name)
    .sort();
  if (!validItems.length) continue;
  stressSpecies.push({
    id: species.id,
    name: species.name,
    baseSpecies: species.baseSpecies,
    abilities: validAbilities,
    items: validItems,
    moves: validMoves.map((id) => dex.moves.get(id).name).sort(),
  });
}
if (new Set(stressSpecies.map((species) => species.baseSpecies)).size < 6) {
  throw new Error("Stress catalog has fewer than six sendable base species");
}
fs.writeFileSync(
  path.join(path.dirname(outputPath), "stress_team_catalog.json"),
  JSON.stringify(
    sortedObject({
      format: bo3Format,
      species: stressSpecies.sort((a, b) => a.id.localeCompare(b.id)),
    }),
    null,
    2,
  ) + "\n",
);
