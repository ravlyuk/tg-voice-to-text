import hashlib
from collections import OrderedDict
from dataclasses import dataclass

SUMMARY_MIN_LENGTH = 200


def can_summarize(transcript: str) -> bool:
    return len(transcript.strip()) > SUMMARY_MIN_LENGTH


type MessageKey = tuple[int, int]
type SummaryKey = tuple[int, int, str]


@dataclass
class StoredTranscript:
    """One transcript as it is currently shown: full text split into the messages on screen."""

    full_text: str
    chunks: tuple[str, ...]
    message_ids: list[int]
    thread_id: int | None = None

    @property
    def anchor_id(self) -> int:
        return self.message_ids[0]


class _BoundedDict[K, V]:
    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._items: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> V | None:
        value = self._items.get(key)
        if value is not None:
            self._items.move_to_end(key)
        return value

    def put(self, key: K, value: V) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)


class SummaryStore:
    """Process-lifetime memory of transcripts and summaries, keyed by chat, bot message and transcript text."""

    def __init__(self, capacity: int = 10_000) -> None:
        self._transcripts: _BoundedDict[MessageKey, StoredTranscript] = _BoundedDict(capacity)
        self._summaries: _BoundedDict[SummaryKey, list[str]] = _BoundedDict(capacity)
        self._loading: set[SummaryKey] = set()

    @staticmethod
    def summary_key(chat_id: int, message_id: int, transcript: str) -> SummaryKey:
        return chat_id, message_id, hashlib.sha256(transcript.encode()).hexdigest()

    def remember_transcript(
        self,
        chat_id: int,
        message_ids: list[int],
        full_text: str,
        chunks: list[str],
        thread_id: int | None,
    ) -> StoredTranscript:
        stored = StoredTranscript(full_text, tuple(chunks), list(message_ids), thread_id)
        for message_id in message_ids:
            self._transcripts.put((chat_id, message_id), stored)
        return stored

    def bind(self, chat_id: int, message_id: int, stored: StoredTranscript) -> None:
        self._transcripts.put((chat_id, message_id), stored)

    def transcript(self, chat_id: int, message_id: int) -> StoredTranscript | None:
        return self._transcripts.get((chat_id, message_id))

    def summary(self, key: SummaryKey) -> list[str] | None:
        return self._summaries.get(key)

    def is_loading(self, key: SummaryKey) -> bool:
        return key in self._loading

    def start_loading(self, key: SummaryKey) -> None:
        self._loading.add(key)

    def finish_loading(self, key: SummaryKey, summaries: list[str] | None) -> None:
        self._loading.discard(key)
        if summaries:
            self._summaries.put(key, summaries)
