// Play seeded games and ask pinned Showdown which orders each player could give.
const {Battle, BattleStream, getPlayerStreams, PRNG, Teams, TeamValidator} = require("../../pokemon-showdown/dist/sim");
const {format, games} = JSON.parse(require("node:fs").readFileSync(0, "utf8"));

// Every order a client can spell, whether or not it makes sense.
const SLOT = ["pass"];
for (let i = 1; i <= 6; i++) SLOT.push(`switch ${i}`);
for (let move = 1; move <= 4; move++) {
    for (const target of ["", " -2", " -1", " 1", " 2"]) {
        for (const mega of ["", " mega"]) SLOT.push(`move ${move}${target}${mega}`);
    }
}
const TURN = SLOT.flatMap(first => SLOT.map(second => `${first}, ${second}`));
let PREVIEW = [""];
for (let i = 0; i < 4; i++) PREVIEW = PREVIEW.flatMap(team => [1, 2, 3, 4, 5, 6].map(slot => team + slot));
PREVIEW = PREVIEW.map(team => `team ${team}`);

// Showdown's own reading of an accepted order. Two spellings of one choice agree.
function meaning(side) {
    return JSON.stringify(side.choice.actions.map(action => [
        action.choice, action.pokemon?.position, action.moveid, action.targetLoc,
        Boolean(action.mega), action.target?.position,
    ]));
}

// Number the meaning of each accepted order, judged by what this player knows.
function legal(battle, id) {
    const copy = Battle.fromJSON(JSON.stringify({...battle.toJSON(), log: [], inputLog: [], messageLog: []}));
    const side = copy.getSide(id);
    // Forget restrictions Showdown enforces but this player's request does not show.
    // Read the request that was sent: the copy rebuilds its own, without revisions.
    for (const [i, shown] of (battle.getSide(id).activeRequest.active ?? []).entries()) {
        const pokemon = side.active[i];
        if (pokemon.trapped === "hidden" && !shown.trapped) pokemon.trapped = false;
        for (const move of pokemon.moveSlots) {
            const offered = shown.moves.some(({id, disabled}) => id === move.id && !disabled);
            if (move.disabled === "hidden" && offered) move.disabled = false;
        }
    }
    // Trying an order can change these on the copy. Restore them each time.
    const known = side.active.map(p => p && [p, {
        maybeTrapped: p.maybeTrapped, maybeDisabled: p.maybeDisabled, maybeLocked: p.maybeLocked,
        switchFlag: p.switchFlag,
    }]);
    const accepted = {};
    const numbers = new Map();
    for (const order of battle.requestState === "teampreview" ? PREVIEW : TURN) {
        for (const entry of known) if (entry) Object.assign(...entry);
        side.clearChoice();
        if (!side.choose(order) || !side.isChoiceDone()) continue;
        const choice = meaning(side);
        if (!numbers.has(choice)) numbers.set(choice, numbers.size);
        accepted[order] = numbers.get(choice);
    }
    return accepted;
}

async function collect(stream) {
    const lines = [];
    for await (const chunk of stream) lines.push(...chunk.split("\n"));
    return lines.filter(line => !line.startsWith("|t:|"));
}

async function play({teams, seed}) {
    const stream = new BattleStream({noCatch: true, keepAlive: true});
    const {p1, p2} = getPlayerStreams(stream);
    const streams = Promise.all([collect(p1), collect(p2)]);
    const battleSeed = "sodium," + seed.toString(16).padStart(32, "0");
    await stream.write(">start " + JSON.stringify({formatid: format, seed: battleSeed}));
    for (const [i, team] of teams.entries()) {
        const problems = new TeamValidator(format).validateTeam(Teams.unpack(team));
        if (problems) throw new Error(problems.join("\n"));
        await stream.write(`>player p${i + 1} ` + JSON.stringify({name: ["Alice", "Bob"][i], team}));
    }
    const {battle} = stream;
    const rng = new PRNG(battleSeed);
    const decisions = {p1: [], p2: []};
    while (!battle.ended) {
        const waiting = battle.sides.filter(side => !side.isChoiceDone());
        if (!waiting.length) throw new Error("No player can act");
        for (const {id} of waiting) {
            for (let done = false; !done;) {
                const accepted = legal(battle, id);
                // Draw from Showdown's choices. p0's mask could never lead to an action it omits.
                const spelling = new Map(Object.entries(accepted).map(([order, choice]) => [choice, order]));
                const order = rng.sample([...spelling.values()]);
                const decision = {accepted, order, refused: ""};
                decisions[id].push(decision);
                const request = JSON.stringify(battle.getSide(id).activeRequest);
                await stream.write(`>${id} ${order}`);
                decision.refused = battle.getSide(id).choice.error;
                // Only a hidden restriction may refuse an order, and doing so must reveal it.
                if (decision.refused && request === JSON.stringify(battle.getSide(id).activeRequest)) {
                    throw new Error(`${battleSeed} ${id} ${order}: ${decision.refused}`);
                }
                done = !decision.refused;
            }
        }
    }
    await stream.writeEnd();
    return {streams: await streams, decisions: [decisions.p1, decisions.p2]};
}

(async () => {
    const results = [];
    for (const game of games) results.push(await play(game));
    process.stdout.write(JSON.stringify(results));
})();
