"""Track one Showdown room using only the connected player's channel."""

from pikapro.rl import ChannelSession
from pikapro.showdown import BattleRoom

from p0.pikapro.seat import Seat

# Only battle progress opens a new event interval. Chat, timestamps and
# choice errors can arrive between an order and its retry.
_BATTLE_LINES = (
    "|-",
    "|move|",
    "|cant|",
    "|switch|",
    "|drag|",
    "|replace|",
    "|swap|",
    "|faint|",
    "|detailschange|",
    "|turn|",
    "|upkeep",
    "|start",
    "|win|",
    "|tie",
)


class LiveBattle:
    """Advance the p0 seat at private request boundaries and on the final exchange."""

    def __init__(self, room: BattleRoom):
        self.session = ChannelSession(room.play_format, username=room.username, team=room.team)
        self.seat: Seat | None = None
        self._pending: list[str] = []

    def feed(self, room: BattleRoom, lines: list[str]) -> bool:
        self.session.feed_many(lines)
        request = room.request
        if self.seat is None:
            if request is None or room.ended:
                return False
            role = request["side"]["id"]
            prefix = "|showteam|p2|" if role == "p1" else "|showteam|p1|"
            sheet = next((line for line in room.lines if line.startswith(prefix)), None)
            if sheet is None:
                return False
            self.seat = Seat(self.session.view, request, sheet)
        else:
            self._pending.extend(line for line in lines if line.startswith(_BATTLE_LINES))
            if room.ended:
                self.seat.finish_channel(self.session.view, self._pending)
            elif request is not self.seat.request:
                self.seat.refresh(self.session.view, request, self._pending)
                self._pending.clear()
        return self.session.needs_action and not room.ended and not self.seat.wait
