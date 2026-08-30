from pydantic import BaseModel, Field

class PredictionInput(BaseModel):
    no_of_dependents: int = Field(description="Number of dependents must be a non-negative integer")
    education: str = Field(description="' Graduate': 1, ' Not Graduate': 0")
    self_employed: bool = Field(description="' Yes': 1, ' No': 0")
    income_annum: float = Field(description="Integer value representing annual income")
    loan_amount: float = Field(description="Integer value representing loan amount")
    loan_term: int = Field(description="Integer value representing loan term in months")
    cibil_score: int = Field(description="Integer value representing cibil score")
    residential_assets_value: float = Field(description="Integer value representing residential assets value")
    commercial_assets_value: float = Field(description="Integer value representing commercial assets value")
    luxury_assets_value: float = Field(description="Integer value representing luxury assets value")
    bank_asset_value: float = Field(description="Integer value representing bank assets value")

class PredictionOutput(BaseModel):
    prediction: int
    model_version: str