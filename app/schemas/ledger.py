from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

EntryType = Literal["CASH", "ENVELOPE", "VOICE", "MANUAL"]
LedgerStatus = Literal["PENDING", "PROCESSING", "COMPLETED", "FAILED"]


class LedgerEntry(BaseModel):
    id: str
    guest_id: Optional[str] = None
    wedding_id: Optional[str] = None
    amount: int
    extracted_name: Optional[str] = None
    status: LedgerStatus
    entry_type: EntryType
    media_url: Optional[str] = None
    created_at: datetime


class ManualEntryIn(BaseModel):
    wedding_id: str = Field(min_length=1)
    amount: int = Field(ge=0)
    extracted_name: str = Field(min_length=1)
    entry_type: Literal["CASH", "ENVELOPE"] = "CASH"
