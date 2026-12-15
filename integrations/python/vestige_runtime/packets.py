"""Client-side reuse for Vestige lookup packets, with explicit context retention."""

import copy
import json

_PASSTHROUGH_FIELDS = (
    "nodes", "neighbors", "totalNodes", "next", "error", "candidates",
    "discovered_handles", "handle", "kind", "contradictionProtected",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _clean_packet_args(arguments):
    args = {k: v for k, v in arguments.items() if k not in ("known_packet_id", "knownPacketId", "contextPacket")}
    args["context_packet"] = True
    return args


class PacketCache:
    def __init__(self):
        self._packets = {}

    @staticmethod
    def key(arguments):
        return canonical(_clean_packet_args(arguments))

    def prepare(self, arguments, *, retained_packet_ids=()):
        if arguments.get("mode", "lookup") != "lookup":
            raise ValueError("packets require lookup mode")
        args = _clean_packet_args(arguments)
        entry = self._packets.get(canonical(args))
        if entry is not None and entry["packetId"] in retained_packet_ids:
            args["known_packet_id"] = entry["packetId"]
        return args

    def accept(self, request, response):
        """Return a small model-facing update. Never silently reuse lost context."""
        key = self.key(request)
        if response.get("notModified") is True:
            entry = self._packets.get(key)
            if entry is None or request.get("known_packet_id") != response.get("packetId") or entry["packetId"] != response.get("packetId"):
                raise ValueError("unacknowledged unchanged packet; retry without known_packet_id")
            return {"packetId": entry["packetId"], "notModified": True}
        packet_id = response.get("packetId")
        complete = (
            isinstance(packet_id, str)
            and len(packet_id) == 64
            and all(c in "0123456789abcdef" for c in packet_id)
            and response.get("evidenceIncomplete") is False
        )
        cards = response.get("results", [])
        if not isinstance(cards, list):
            raise ValueError("packet results must be an array")
        update = {
            "packetId": packet_id if complete else None,
            "notModified": False,
            "evidenceIncomplete": not complete,
            "results": copy.deepcopy(cards),
            **{f: copy.deepcopy(response[f]) for f in _PASSTHROUGH_FIELDS if f in response},
        }
        if complete:
            self._packets[key] = copy.deepcopy(update)
        else:
            self._packets.pop(key, None)
        return update

    def clear(self):
        self._packets.clear()


def select_tool_definitions(catalog, names):
    indexed = {tool["name"]: tool for tool in catalog}
    if len(indexed) != len(catalog):
        raise ValueError("duplicate tool definitions")
    requested = set(names)
    if missing := (requested - indexed.keys()):
        raise ValueError("unknown tools: " + ", ".join(sorted(missing)))
    return [copy.deepcopy(indexed[name]) for name in sorted(requested)]
