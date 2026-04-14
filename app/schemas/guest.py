from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class Guest(BaseModel):
    id: str
    wedding_id: Optional[str] = None
    name: str
    relation: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    created_at: datetime


class GuestCreate(BaseModel):
    wedding_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    relation: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None


class GuestBulkRow(BaseModel):
    name: str = Field(min_length=1)
    relation: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None


class GuestBulkIn(BaseModel):
    wedding_id: str = Field(min_length=1)
    rows: list[GuestBulkRow]


class GuestBulkOut(BaseModel):
    inserted: int
