// Reproduce both private streams from accepted orders, without a server.
const {BattleStream, getPlayerStreams, Teams, TeamValidator} = require("../../pokemon-showdown/dist/sim");
const {teams, games} = JSON.parse(require("node:fs").readFileSync(0, "utf8"));

async function collect(stream, allowErrors) {
    const lines = [];
    for await (const chunk of stream) {
        for (const line of chunk.split("\n")) {
            if (!allowErrors && line.startsWith("|error|")) throw new Error(line);
            if (!line.startsWith("|t:|")) lines.push(line);
        }
    }
    return lines;
}

async function replay(game) {
    const stream = new BattleStream({noCatch: true, keepAlive: true});
    const {p1, p2, spectator} = getPlayerStreams(stream);
    const channels = [collect(p1, game.retry), collect(p2, game.retry)];
    if (game.spectator) channels.push(collect(spectator, false));
    const views = Promise.all(channels);
    const start = {formatid: process.argv[2], seed: game.seed};
    await stream.write(">start " + JSON.stringify(start));
    for (const [i, team] of (game.teams ?? teams).entries()) {
        if (game.validateTeams) {
            const problems = new TeamValidator(process.argv[2]).validateTeam(Teams.unpack(team));
            if (problems) throw new Error(problems.join("\n"));
        }
        const name = i === 0 ? "Alice" : "Bob";
        await stream.write(`>player p${i + 1} ` + JSON.stringify({name, team}));
    }
    for (const order of game.orders) {
        if (!/^p[12] [^\r\n]+$/.test(order)) throw new Error(order);
        await stream.write(">" + order);
    }
    if (Boolean(stream.battle.ended) === Boolean(game.partial) || stream.battle.turn !== game.turns) {
        throw new Error("Unexpected end of game for " + game.seed);
    }
    await stream.writeEnd();
    return views;
}

Promise.all(games.map(replay)).then(result => process.stdout.write(JSON.stringify(result)));
