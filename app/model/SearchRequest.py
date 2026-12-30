from pydantic import BaseModel
from typing import Optional, List


class SearchRequest(BaseModel):
    names: Optional[List[str]] = None
    fis_codes: Optional[List[int]] = None
    place: Optional[str] = None
    hill_type: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    category: Optional[List[str]] = None
    limit: Optional[int] = None
    session_type: Optional[str] = None




