"""Request and response contracts for the scoring API (Pydantic v2)."""
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_BATCH = 1000


class Transaction(BaseModel):
    """One raw transaction, as the checkout system would send it. Unknown fields are rejected
    so that a typo in a field name does not silently become a missing value."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    transaction_id: str = Field(..., min_length=1, max_length=64)
    amount: float = Field(..., gt=0, le=1_000_000, description="order value, must be positive")
    quantity: int = Field(..., ge=1, le=1000)
    account_age_days: Optional[int] = Field(None, ge=0, le=36500,
                                            description="days since the account was opened; null if unknown")
    customer_age: Optional[float] = Field(None, description="out-of-range ages are treated as missing")
    payment_method: Optional[str] = Field(None, max_length=40)
    product_category: Optional[str] = Field(None, max_length=40)
    device: Optional[str] = Field(None, max_length=40)
    transaction_date: Optional[datetime] = None
    shipping_address: Optional[str] = Field(None, max_length=500)
    billing_address: Optional[str] = Field(None, max_length=500)

    @field_validator("amount")
    @classmethod
    def finite_amount(cls, v):
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("amount must be a finite number")
        return v


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: List[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    flag_for_review: bool
    threshold: float
    source: Literal["model", "fallback"]
    warnings: List[str] = []


class PredictResponse(BaseModel):
    model_version: str
    decision_rule: str
    predictions: List[Prediction]


class ErrorResponse(BaseModel):
    error: str
    detail: object = None
