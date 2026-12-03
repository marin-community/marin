# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineStore records of the static preference pairs supplied to the trainer."""

from collections.abc import Iterator, Sequence
from typing import Literal

from pydantic import BaseModel

from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.schema import arrow_schema
from finestore.store import DataStore

PREFERENCE_PAIRS_TABLE = "preference_pairs"


class PreferenceCompletion(BaseModel):
    text: str
    token_ids: list[int]
    loss_mask: list[int]


class PreferencePairRow(BaseModel):
    attempt_id: str
    pair_id: str
    phase: Literal["train", "eval"]
    step: int
    evaluation: str | None = None
    dataset_uid: str
    data_source: str | None = None
    prompt_messages_json: str | None = None
    prompt_token_ids: list[int]
    chosen: PreferenceCompletion
    rejected: PreferenceCompletion


class PreferencePairLog:
    """Buffer complete pairs for publication in the run's FineStore."""

    def __init__(self, records_uri: str):
        self._store = DataStore.open(records_uri)
        self._table = self._store.table(
            PREFERENCE_PAIRS_TABLE,
            primary_key=("attempt_id", "pair_id"),
            schema=arrow_schema(PreferencePairRow),
            on_conflict=OnConflict.SUPERSEDE,
        )

    def write(self, pairs: Sequence[PreferencePairRow]) -> None:
        self._table.extend(pair.model_dump() for pair in pairs)

    def close(self) -> None:
        self._store.close()


def iter_preference_pairs(records_uri: str, *, attempt_id: str) -> Iterator[PreferencePairRow]:
    """Read the recorded pairs for a run attempt."""
    for row in ReadView(records_uri).iter_rows(PREFERENCE_PAIRS_TABLE, where=[("attempt_id", "==", attempt_id)]):
        yield PreferencePairRow.model_validate(row)
