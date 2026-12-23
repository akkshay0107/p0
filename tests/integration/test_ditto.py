import asyncio

import pytest

from p0.teams.corpus import pack_showdown_team
from tests.integration.helpers import CapturePlayer, play_games

DITTO_TEAM = """
Ditto @ Choice Scarf
Ability: Imposter
Level: 50
Jolly Nature
- Transform

Charizard @ Charizardite Y
Ability: Blaze
Level: 50
Modest Nature
- Heat Wave
- Solar Beam
- Protect
- Weather Ball

Whimsicott @ Focus Sash
Ability: Prankster
Level: 50
Timid Nature
- Moonblast
- Tailwind
- Encore
- Protect

Garchomp @ Sitrus Berry
Ability: Rough Skin
Level: 50
Jolly Nature
- Earthquake
- Dragon Claw
- Rock Slide
- Protect

Kingambit @ Black Glasses
Ability: Defiant
Level: 50
Adamant Nature
- Kowtow Cleave
- Sucker Punch
- Protect
- Low Kick

Glimmora @ Shuca Berry
Ability: Corrosion
Level: 50
Modest Nature
- Power Gem
- Sludge Bomb
- Earth Power
- Protect
"""

OPPONENT_TEAM = """
Pikachu @ Light Ball
Ability: Static
Level: 50
Jolly Nature
- Fake Out
- Protect
- Thunderbolt
- Electroweb

Charizard @ Charizardite Y
Ability: Blaze
Level: 50
Modest Nature
- Heat Wave
- Solar Beam
- Protect
- Weather Ball

Whimsicott @ Focus Sash
Ability: Prankster
Level: 50
Timid Nature
- Moonblast
- Tailwind
- Encore
- Protect

Garchomp @ Sitrus Berry
Ability: Rough Skin
Level: 50
Jolly Nature
- Earthquake
- Dragon Claw
- Rock Slide
- Protect

Kingambit @ Black Glasses
Ability: Defiant
Level: 50
Adamant Nature
- Kowtow Cleave
- Sucker Punch
- Protect
- Low Kick

Glimmora @ Shuca Berry
Ability: Corrosion
Level: 50
Modest Nature
- Power Gem
- Sludge Bomb
- Earth Power
- Protect
"""


class ProtectPlayer(CapturePlayer):
    def __init__(self, mega: bool):
        self.mega = mega
        self.observed = []
        self.moves = []
        self.after_mega = []

    async def choose(self, rooms) -> list[str | None]:
        (room,) = rooms
        if room.turn >= 2 and not self.mega:
            self.decide(room)
            await self.client.send("/forfeit", room.id)
            return [None]
        return [self.decide(room)]

    def decide(self, room):
        seat = room.state.seat
        seat.consume()
        if seat.teampreview:
            return "team 1234"
        assert room.request is not None
        orders = []
        for position, active in enumerate(seat.active_pokemon):
            slot = seat.decision.slots[position]
            if active.is_transformed and active.species != "ditto":
                self.observed.append(
                    (active.species, active.base_species, active.item, slot.can_mega)
                )
                self.moves.append(frozenset(active.moves))
                if any(
                    foe and foe.species == "charizardmegay" for foe in seat.opponent_active_pokemon
                ):
                    self.after_mega.append(self.observed[-1])
                assert active.moves
            move = next(
                i
                for i, m in enumerate(room.request["active"][position]["moves"], 1)
                if m["id"] == "protect"
            )
            mega = self.mega and active.base_species == "charizard" and slot.can_mega
            orders.append(f"move {move}" + (" mega" if mega else ""))
        return ", ".join(orders)


class TestDitto:
    @pytest.mark.integration
    @pytest.mark.heavy
    @pytest.mark.asyncio
    async def test_live_ditto_transform_proxy_integration(self, showdown_server):
        first, second = ProtectPlayer(False), ProtectPlayer(True)
        teams = tuple(map(pack_showdown_team, (DITTO_TEAM, OPPONENT_TEAM)))
        await asyncio.wait_for(
            play_games(
                showdown_server, first, second, teams, names=("DittoTrackerA", "DittoTrackerB")
            ),
            timeout=60.0,
        )
        assert first.observed
        assert ("charizard", "charizard", "choicescarf", False) in first.observed
        assert ("charizard", "charizard", "choicescarf", False) in first.after_mega
        assert frozenset({"heatwave", "solarbeam", "protect", "weatherball"}) in first.moves
