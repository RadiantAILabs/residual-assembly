"""Model-addressed storage of symbolic evidence references in the Qwen float32 bank."""

import json
from hashlib import sha256
from struct import Struct
from threading import Lock

# uint16 big-endian byte length, packet SHA-256, reference/citation SHA-256, UTF-8 JSON.
_HEADER = Struct(">H32s32s")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _packet_digest(packet):
    from .search import validate_packet

    validate_packet(packet)
    # Labels, boundaries and insertion order distinguish even identical joined note text.
    return sha256(_json([packet.get("id"), packet["question"], list(packet["notes"].items())])).digest()


def _citation_digest(document, data, citation_bytes):
    digest = sha256(document)
    digest.update(data)
    digest.update(citation_bytes)
    return digest.digest()


class EvidenceMemory:
    """One execution's bank. An absent slot recalls as None, a present slot as an evidence_set."""

    def __init__(self, native, packet):
        from .latent_memory import LatentMemory

        self._native = native
        self._packet = packet
        self._document = _packet_digest(packet)
        self._memory = LatentMemory.from_engine(native.engine)
        self._bank = self._memory.empty_bank()
        self._lock = Lock()

    def _validate(self, slot):
        if not isinstance(slot, str) or slot not in self._memory.registers:
            raise ValueError("Expected a single memory address D, I, J, K or M")
        if _packet_digest(self._packet) != self._document:
            raise ValueError("The original search packet has changed")
        presence = self._bank[:, -1]
        if not ((presence == 0) | (presence == 1)).all():
            raise ValueError("Invalid evidence bank presence bit")

    def _rebuild(self, refs):
        from .search_evidence import collect_evidence

        if not isinstance(refs, list):
            raise ValueError("Expected an ordered array of evidence references")
        notes = self._packet["notes"]
        parts = []
        for ref in refs:
            if not isinstance(ref, list) or len(ref) != 3:
                raise ValueError("Invalid evidence reference")
            name, address, chars = ref
            if (not isinstance(name, str) or not name or not isinstance(address, str)
                    or address not in notes or not isinstance(chars, list) or len(chars) != 2
                    or any(type(offset) is not int for offset in chars)):
                raise ValueError("Invalid evidence name, label or note offsets")
            start, end = chars
            note = notes[address]
            if not 0 <= start < end <= len(note):
                raise ValueError("Evidence offsets outside original note")
            # collect_evidence checks uniqueness for slices and uses the original document encoding.
            read = dict(name=name, address=address, source_text=note, value=note[start:end],
                        value_span=chars)
            parts.append((read, chars != [0, len(note)]))
        return collect_evidence(self._native, self._packet, parts)

    def store(self, evidence, slot):
        """Validate and write a collected set, returning its canonical typed value."""
        with self._lock:
            self._validate(slot)
            if (not isinstance(evidence, dict) or evidence.get("kind") != "evidence_set"
                    or not isinstance(evidence.get("sources"), list)
                    or not all(isinstance(s, dict) for s in evidence["sources"])):
                raise ValueError("Expected a typed evidence_set")
            refs = [[s.get("name"), s.get("address"), s.get("note_chars")] for s in evidence["sources"]]
            data = _json(refs)
            if len(data) > self._memory.width - _HEADER.size:
                raise ValueError("Evidence references exceed the memory row capacity")
            canonical = self._rebuild(refs)
            citation_bytes = _json(canonical)
            public = {key: evidence.get(key) for key in canonical}
            if _json(public) != citation_bytes:
                raise ValueError("Evidence disagrees with the original packet or tokenizer")
            checksum = _citation_digest(self._document, data, citation_bytes)
            frame = _HEADER.pack(len(data), self._document, checksum) + data
            payload = self._memory.empty.new_zeros((self._memory.width,))
            payload[:len(frame)] = payload.new_tensor(list(frame))
            bank, result, present = self._memory.advance(self._bank, "B", slot, payload)
            if not present or not result.equal(payload):
                raise RuntimeError("Qwen write did not return the stored evidence payload")
            self._bank = bank
            return canonical

    def recall(self, slot):
        """Read the routed row and reconstruct all source witnesses with the packet tokenizer."""
        with self._lock:
            self._validate(slot)
            empty = self._memory.empty[:-1]
            bank, payload, present = self._memory.advance(self._bank, "A", slot, empty)
            if not bank.equal(self._bank):
                raise RuntimeError("Qwen read changed the evidence bank")
            if not present:
                if not payload.equal(empty):
                    raise ValueError("Absent evidence slot has a corrupt empty marker")
                return None
            octets = payload.byte()
            if not payload.equal(octets.float()):
                raise ValueError("Evidence payload contains a non-byte cell")
            frame = bytes(octets.tolist())
            size, document, checksum = _HEADER.unpack_from(frame)
            end = _HEADER.size + size
            if size == 0 or end > len(frame) or any(frame[end:]):
                raise ValueError("Invalid evidence payload length or padding")
            if document != self._document:
                raise ValueError("Evidence belongs to a different search packet")
            data = frame[_HEADER.size:end]
            try:
                refs = json.loads(data.decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                raise ValueError("Invalid encoded evidence references") from exc
            evidence = self._rebuild(refs)
            if _citation_digest(document, data, _json(evidence)) != checksum:
                raise ValueError("Corrupt evidence references or changed tokenizer witnesses")
            return evidence
