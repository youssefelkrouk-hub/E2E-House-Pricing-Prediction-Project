"""Pydantic v2 request and response schemas for the House Price Prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

NeighborhoodLiteral = Literal[
    "Blmngtn",
    "Blueste",
    "BrDale",
    "BrkSide",
    "ClearCr",
    "CollgCr",
    "Crawfor",
    "Edwards",
    "Gilbert",
    "IDOTRR",
    "MeadowV",
    "Mitchel",
    "NAmes",
    "NPkVill",
    "NWAmes",
    "NoRidge",
    "NridgHt",
    "OldTown",
    "SWISU",
    "Sawyer",
    "SawyerW",
    "Somerst",
    "StoneBr",
    "Timber",
    "Veenker",
]

QualityGradeLiteral = Literal["Ex", "Gd", "TA", "Fa", "Po"]
OptionalQualityGradeLiteral = Literal["None", "Ex", "Gd", "TA", "Fa", "Po"]


class HouseFeatures(BaseModel):
    """Input features for predicting an Ames residential sale price (USD).

    Critical predictors are required; secondary predictors default to training-set
    medians, modes, or `"None"` (semantic absence) consistent with notebook 02.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # --- Critical required features ---
    OverallQual: int = Field(..., ge=1, le=10, description="Overall material and finish quality (1-10)")
    GrLivArea: float = Field(..., gt=0, le=20000, description="Above grade living area (sq ft)")
    TotalBsmtSF: float = Field(..., ge=0, le=20000, description="Total basement area (sq ft)")
    first_flr_sf: float = Field(..., alias="1stFlrSF", gt=0, le=20000, description="First floor area (sq ft)")
    second_flr_sf: float = Field(..., alias="2ndFlrSF", ge=0, le=20000, description="Second floor area (sq ft)")
    GarageCars: int = Field(..., ge=0, le=10, description="Size of garage in car capacity")
    YearBuilt: int = Field(..., ge=1800, le=2100, description="Original construction year")
    YearRemodAdd: int = Field(..., ge=1800, le=2100, description="Remodel year")
    YrSold: int = Field(..., ge=1900, le=2100, description="Year sold")
    Neighborhood: NeighborhoodLiteral = Field(..., description="Physical location within Ames city limits")
    FullBath: int = Field(..., ge=0, le=10, description="Full bathrooms above grade")
    HalfBath: int = Field(..., ge=0, le=10, description="Half bathrooms above grade")
    LotArea: float = Field(..., gt=0, le=500000, description="Lot size (sq ft)")

    # --- Secondary optional features (defaults match training-set medians / modes / 'None') ---
    MSSubClass: int = Field(50, ge=20, le=190)
    MSZoning: Literal["A", "C (all)", "FV", "I", "RH", "RL", "RP", "RM"] = "RL"
    LotFrontage: float = Field(70.0, ge=0, le=500)
    Street: Literal["Grvl", "Pave"] = "Pave"
    Alley: Literal["None", "Grvl", "Pave"] = "None"
    LotShape: Literal["IR1", "IR2", "IR3", "Reg"] = "Reg"
    LandContour: Literal["Bnk", "HLS", "Low", "Lvl"] = "Lvl"
    Utilities: Literal["AllPub", "NoSewr", "NoSeWa", "ELO"] = "AllPub"
    LotConfig: Literal["Corner", "CulDSac", "FR2", "FR3", "Inside"] = "Inside"
    LandSlope: Literal["Gtl", "Mod", "Sev"] = "Gtl"
    Condition1: str = "Norm"
    Condition2: str = "Norm"
    BldgType: Literal["1Fam", "2fmCon", "Duplex", "Twnhs", "TwnhsE"] = "1Fam"
    HouseStyle: str = "1Story"
    OverallCond: int = Field(5, ge=1, le=10)
    RoofStyle: str = "Gable"
    RoofMatl: str = "CompShg"
    Exterior1st: str = "VinylSd"
    Exterior2nd: str = "VinylSd"
    MasVnrType: Literal["None", "BrkCmn", "BrkFace", "CBlock", "Stone"] = "None"
    MasVnrArea: float = Field(0.0, ge=0, le=5000)
    ExterQual: QualityGradeLiteral = "TA"
    ExterCond: QualityGradeLiteral = "TA"
    Foundation: str = "PConc"
    BsmtQual: OptionalQualityGradeLiteral = "None"
    BsmtCond: OptionalQualityGradeLiteral = "None"
    BsmtExposure: Literal["None", "Av", "Gd", "Mn", "No"] = "None"
    BsmtFinType1: Literal["None", "ALQ", "BLQ", "GLQ", "LwQ", "Rec", "Unf"] = "None"
    BsmtFinSF1: float = Field(384.0, ge=0, le=10000)
    BsmtFinType2: Literal["None", "ALQ", "BLQ", "GLQ", "LwQ", "Rec", "Unf"] = "None"
    BsmtFinSF2: float = Field(0.0, ge=0, le=10000)
    BsmtUnfSF: float = Field(480.0, ge=0, le=10000)
    Heating: str = "GasA"
    HeatingQC: QualityGradeLiteral = "Ex"
    CentralAir: Literal["N", "Y"] = "Y"
    Electrical: str = "SBrkr"
    LowQualFinSF: float = Field(0.0, ge=0, le=5000)
    BsmtFullBath: int = Field(0, ge=0, le=5)
    BsmtHalfBath: int = Field(0, ge=0, le=5)
    BedroomAbvGr: int = Field(3, ge=0, le=15)
    KitchenAbvGr: int = Field(1, ge=0, le=5)
    KitchenQual: QualityGradeLiteral = "TA"
    TotRmsAbvGrd: int = Field(6, ge=1, le=20)
    Functional: str = "Typ"
    Fireplaces: int = Field(1, ge=0, le=10)
    FireplaceQu: OptionalQualityGradeLiteral = "None"
    GarageType: str = "None"
    GarageYrBlt: float = Field(1980.0, ge=1800, le=2100)
    GarageFinish: Literal["None", "Fin", "RFn", "Unf"] = "None"
    GarageArea: float = Field(482.0, ge=0, le=5000)
    GarageQual: OptionalQualityGradeLiteral = "None"
    GarageCond: OptionalQualityGradeLiteral = "None"
    PavedDrive: Literal["N", "P", "Y"] = "Y"
    WoodDeckSF: float = Field(0.0, ge=0, le=5000)
    OpenPorchSF: float = Field(27.0, ge=0, le=5000)
    EnclosedPorch: float = Field(0.0, ge=0, le=5000)
    three_ssn_porch: float = Field(0.0, alias="3SsnPorch", ge=0, le=5000)
    ScreenPorch: float = Field(0.0, ge=0, le=5000)
    PoolArea: float = Field(0.0, ge=0, le=5000)
    PoolQC: OptionalQualityGradeLiteral = "None"
    Fence: Literal["None", "GdPrv", "GdWo", "MnPrv", "MnWw"] = "None"
    MiscFeature: Literal["None", "Elev", "Gar2", "Othr", "Shed", "TenC"] = "None"
    MiscVal: float = Field(0.0, ge=0, le=100000)
    MoSold: int = Field(6, ge=1, le=12)
    SaleType: str = "WD"
    SaleCondition: str = "Normal"


class PredictionResponse(BaseModel):
    """Response payload for house sale price prediction."""

    predicted_price: float = Field(..., description="Predicted sale price in USD")
    currency: str = Field(default="USD", description="Currency code")
    model_name: str = Field(..., description="Selected production model name")
    model_version: str = Field(..., description="Model artifact version / training timestamp")


class HealthResponse(BaseModel):
    """API health status payload."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
