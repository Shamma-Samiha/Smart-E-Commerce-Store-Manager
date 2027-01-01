from pydantic import BaseModel, Field, ConfigDict


# Validate chatbot input
class ChatRequest(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=2, max_length=500)




# Validate recommendation input
class RecommendRequest(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str | None = Field(default=None, min_length=2, max_length=500)
    product_id: str | None = Field(default=None, min_length=2)
    top_k: int = Field(default=5, ge=1)
    max_price: float | None = Field(default=None, ge=0)