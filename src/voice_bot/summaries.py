import hashlib
from collections import OrderedDict
from dataclasses import dataclass

SUMMARY_MIN_LENGTH = 200


def can_summarize(transcript: str) -> bool:
    return len(transcript.strip()) > SUMMARY_MIN_LENGTH


type MessageKey = tuple[int, int]
type SummaryKey = tuple[int, int, str]


@dataclass(frozen=True, slots=True)
class StoredTranscript:
    full_text: str
    first_chunk: str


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
        self._summaries: _BoundedDict[SummaryKey, str] = _BoundedDict(capacity)
        self._loading: set[SummaryKey] = set()

    @staticmethod
    def summary_key(chat_id: int, message_id: int, transcript: str) -> SummaryKey:
        return chat_id, message_id, hashlib.sha256(transcript.encode()).hexdigest()

    def remember_transcript(self, chat_id: int, message_id: int, full_text: str, first_chunk: str) -> None:
        self._transcripts.put((chat_id, message_id), StoredTranscript(full_text, first_chunk))

    def transcript(self, chat_id: int, message_id: int) -> StoredTranscript | None:
        return self._transcripts.get((chat_id, message_id))

    def summary(self, key: SummaryKey) -> str | None:
        return self._summaries.get(key)

    def is_loading(self, key: SummaryKey) -> bool:
        return key in self._loading

    def start_loading(self, key: SummaryKey) -> None:
        self._loading.add(key)

    def finish_loading(self, key: SummaryKey, summary: str | None) -> None:
        self._loading.discard(key)
        if summary:
            self._summaries.put(key, summary)
