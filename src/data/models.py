"""
=================== Data Models =================
Pydantic models for User, Item, and Interaction
"""
from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class Interaction(BaseModel):
    """User interaction with an item"""
    item_id: str
    timestamp: datetime
    interaction_type: str = Field(..., pattern="^(purchase|view|cart)$")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class Item(BaseModel):
    """Item in the catalog"""
    id: str
    title: str
    description: str
    category: str
    price: float = Field(..., ge=0.0)
    attributes: Dict[str, Any] = Field(default_factory=dict)
    
    def to_text(self) -> str:
        """Convert item to text for embedding"""
        attrs_str = ", ".join([f"{k}: {v}" for k, v in self.attributes.items()])
        return f"{self.title}. {self.description}. Category: {self.category}. Price: ${self.price:.2f}. {attrs_str}"


class User(BaseModel):
    """User with interaction history"""
    id: str
    long_term_history: List[Interaction] = Field(default_factory=list)
    session_history: List[Interaction] = Field(default_factory=list)
    
    def get_all_interactions(self) -> List[Interaction]:
        """Get combined history (long-term + session)"""
        return self.long_term_history + self.session_history
    
    def to_context_text(self) -> str:
        """Convert user history to text for embedding"""
        interactions = self.get_all_interactions()
        if not interactions:
            return ""
        
        # Group by interaction type
        purchases = [i for i in interactions if i.interaction_type == "purchase"]
        views = [i for i in interactions if i.interaction_type == "view"]
        
        text_parts = []
        if purchases:
            text_parts.append(f"Purchased {len(purchases)} items")
        if views:
            text_parts.append(f"Viewed {len(views)} items")
        
        return ". ".join(text_parts)


class RankedItem(BaseModel):
    """Ranked recommendation result"""
    item_id: str
    rank: int
    explanation: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    item: Optional[Item] = None  # Populated after ranking

