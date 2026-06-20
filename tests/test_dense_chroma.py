from r2ai_retriever.dense_chroma import _delete_stale_vectors


class FakeCollection:
    def __init__(self) -> None:
        self.ids = ["keep", "stale-2", "stale-1"]
        self.deleted: list[list[str]] = []

    def get(self, include):
        assert include == []
        return {"ids": self.ids}

    def delete(self, ids):
        self.deleted.append(ids)


def test_delete_stale_vectors_is_batched_and_deterministic() -> None:
    collection = FakeCollection()

    deleted = _delete_stale_vectors(collection, {"keep"}, batch_size=1)

    assert deleted == 2
    assert collection.deleted == [["stale-1"], ["stale-2"]]
