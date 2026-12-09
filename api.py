"""Bonus: FastAPI wrapper around predict.py.

Run:   uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from predict import InputValidationError, ModelNotFoundError, load_model, predict_customer

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model ONCE at startup (not on every request)."""
    try:
        _state["bundle"] = load_model()
    except ModelNotFoundError as exc:
        _state["error"] = str(exc)
    yield
    _state.clear()


app = FastAPI(title="Bank term-deposit propensity (pre-call)", version="1.0", lifespan=lifespan)


class Customer(BaseModel):
    """The 19 pre-call features. Aliases keep the exact CSV column names (e.g. 'emp.var.rate').
    `duration` is NOT a field: if a caller sends it, it is passed on, warned about and ignored."""
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    age: float
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: float
    pdays: float
    previous: float
    poutcome: str
    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx")
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed")


class Prediction(BaseModel):
    prediction: str
    probability_yes: float
    threshold: float
    recommend_contact: bool
    warnings: list[str] = []


@app.get("/health")
def health():
    ok = "bundle" in _state
    return {"status": "ok" if ok else "model_not_loaded", "detail": _state.get("error")}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    if "bundle" not in _state:
        raise HTTPException(status_code=503, detail=_state.get("error", "Model not loaded"))
    record = customer.model_dump(by_alias=True)          # dotted names back, plus any extra keys
    try:
        return predict_customer(record, _state["bundle"])
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
