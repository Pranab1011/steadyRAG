"""Stand-ins for the models and Claude, shared by the service tests."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np

DIMS = 64


def words(text: str) -> set[str]:
    return {w.strip("?.,!").lower() for w in text.split() if len(w.strip("?.,!")) > 2}


class HashEncoder:
    """Bag of words hashed into DIMS dimensions, normalised: texts sharing words score high."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        self.calls += 1
        out = np.zeros((len(texts), DIMS), dtype=np.float32)
        for row, text in enumerate(texts):
            for w in words(text):
                out[row, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIMS] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class OverlapReranker:
    def __init__(self):
        self.calls = 0

    def predict(self, pairs, batch_size=32, **kwargs):
        self.calls += 1
        return np.array([len(words(q) & words(p)) for q, p in pairs], dtype=float)


def delta(kind, **fields):
    return SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type=kind, **fields))


def message(text="", stop_reason="end_turn", model="claude-haiku-5-5", input_tokens=1000, output_tokens=100):
    return SimpleNamespace(stop_reason=stop_reason, model=model,
                           content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                                                 cache_read_input_tokens=0, cache_creation_input_tokens=0))


class FakeStream:
    def __init__(self, events, final, fail_after=None):
        self.events, self.final, self.fail_after = events, final, fail_after

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        return self._events()

    async def _events(self):
        for n, event in enumerate(self.events):
            if self.fail_after is not None and n == self.fail_after:
                raise ConnectionError("stream broke")
            yield event

    async def get_final_message(self):
        return self.final


class FakeClaude:
    """Answers from the first search result when it shares a word with the question, else refuses.

    Rewrites a follow-up by putting the first question of the conversation in front of it.
    `fail` raises a connection error on that many calls first.
    """

    def __init__(self, fail: int = 0, fail_after: int | None = None):
        self.streams, self.creates, self.fail, self.fail_after = [], [], fail, fail_after
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream, create=self.create))

    def stream(self, **request):
        self.streams.append(request)
        if self.fail:
            self.fail -= 1
            raise ConnectionError("cannot reach the API")
        content = request["messages"][0]["content"]
        question = content[-1]["text"]
        first = content[0]
        if words(question) & words(first["content"][0]["text"]):
            text = "From the first passage."
            events = [delta("text_delta", text="From the "), delta("citations_delta",
                      citation=SimpleNamespace(search_result_index=0)), delta("text_delta", text="first passage.")]
        else:
            text = "NO ANSWER: the passages do not say."
            events = [delta("text_delta", text=text)]
        fail_after, self.fail_after = self.fail_after, None
        return FakeStream(events, message(text), fail_after)

    async def create(self, **request):
        self.creates.append(request)
        last = request["messages"][0]["content"]
        first_question = last.split("User: ", 1)[1].split("\n", 1)[0]
        follow_up = last.rsplit("Last message: ", 1)[1]
        return message(json.dumps({"question": f"{first_question} {follow_up}"}), input_tokens=200, output_tokens=20)
