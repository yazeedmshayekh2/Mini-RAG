"""Contract: what every store that supports KeywordSearch must do."""

import pytest

from src.stores.vectordb.VectorDBSchemas import KeywordQuery, VectorRecord

KEYWORD_BACKENDS = ["pgvector"]  # Qdrant does not implement KeywordSearch

pytestmark = pytest.mark.parametrize("store", KEYWORD_BACKENDS, indirect=True)


def record(id, text, project="p1", asset="a1") -> VectorRecord:
    return VectorRecord(
        id=id,
        project_id=project,
        vector=[1.0, 0.0, 0.0],  # the same for all: only the words matter here
        text=text,
        metadata={"asset_id": asset},
    )


def words(text, project="p1", **options) -> KeywordQuery:
    return KeywordQuery(project_id=project, text=text, **options)


@pytest.fixture
async def invoices(store, spec) -> str:
    await store.upsert(
        spec.name,
        [
            record("inv42", "Invoice INV-2024-0042 total 900 riyals"),
            record("inv43", "Invoice INV-2024-0043 total 150 riyals"),
            record("lunch", "Lunch menu for Sunday", asset="a2"),
        ],
    )
    return spec.name


async def test_exact_code_comes_first(store, invoices):
    hits = await store.keyword_search(invoices, words("INV-2024-0042"))

    assert hits[0].id == "inv42"


async def test_a_full_question_still_finds_the_chunks(store, invoices):
    question = "What does invoice INV-2024-0042 cost?"

    hits = await store.keyword_search(invoices, words(question))

    assert hits[0].id == "inv42"
