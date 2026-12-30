from typing import Optional

from pydantic import BaseModel, Field


class RetrievedDocument(BaseModel):
    text: str
    score: float
    metadata: Optional[dict] = Field(default_factory=dict)
