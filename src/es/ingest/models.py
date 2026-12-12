"""Normalized document model shared by every source."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Source = Literal[
    "slack",
    "gmail",
    "linear",
    "google_drive",
    "hubspot",
    "fireflies",
    "github",
    "jira",
    "confluence",
]
SOURCES: tuple[str, ...] = Source.__args__  # type: ignore[attr-defined]


class Message(BaseModel):
    """One message inside a Slack thread or email thread."""

    author: str
    text: str
    ts: datetime | None = None
    headers: dict[str, str] = Field(default_factory=dict)


class Document(BaseModel):
    doc_id: str  # dsid_..., matches questions.jsonl expected_doc_ids
    source: Source
    title: str
    text: str  # full body without the title line
    path: str  # path from uuid_index.json, e.g. slack/eng-ml/123-foo.json
    container: str | None = None  # channel / space / repo / mailbox / team folder
    url: str  # citation target (synthetic: the corpus has no real URLs)
    ts: datetime | None = None
    key: str | None = None  # ticket / PR key, e.g. SUP-28455, ENG-507777, pr-936412
    authors: list[str] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)  # slack + gmail only
    acl_groups: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        return len(self.text)
