from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field


class Wedding(BaseModel):
    id: str
    event_name: Optional[str] = None
    event_date: Optional[date] = None
    created_at: datetime


class WeddingCreate(BaseModel):
    event_name: str = Field(min_length=1)
    event_date: Optional[date] = None
