from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# Schemas Prédiction (réponse d'un appel /predict)
# ─────────────────────────────────────────────────────────────

class PredictionResultItem(BaseModel):
    zone_id:        str           = Field(..., example="parcelle_Taï_A1")
    filename:       Optional[str] = Field(None, example="satellite_45.png")
    score:          float         = Field(..., example=0.89)
    prediction:     str           = Field(..., example="Déforestée")
    confidence:     float         = Field(..., example=78.0)
    margin_error:   float         = Field(..., example=0.03)
    interval_95:    List[float]   = Field(..., example=[0.86, 0.92])
    n_samples:      int           = Field(..., example=50)
    previous_state: str           = Field(..., example="Intacte")
    alert:          bool          = Field(..., description="True si changement Intacte→Déforestée")

class BatchPredictionResponse(BaseModel):
    results: List[PredictionResultItem]

# ─────────────────────────────────────────────────────────────
# Schemas ZoneDetectionLog (lecture historique)
# ─────────────────────────────────────────────────────────────

class DetectionLogItem(BaseModel):
    id:              int
    zone_id:         str
    filename:        Optional[str]
    prediction:      str
    previous_state:  str
    score:           float
    confidence:      float
    margin_error:    float
    interval_95_low: float
    interval_95_high:float
    alert:           bool
    detected_at:     datetime

    model_config = ConfigDict(from_attributes=True)

class ZoneHistoryResponse(BaseModel):
    zone_id:         str
    state:           str
    last_confidence: Optional[float]
    updated_at:      Optional[datetime]
    logs:            List[DetectionLogItem] = []

    model_config = ConfigDict(from_attributes=True)

class AllZonesResponse(BaseModel):
    total_zones:      int
    total_detections: int
    zones:            List[ZoneHistoryResponse]

# ─────────────────────────────────────────────────────────────
# Schemas Statistiques Annuelles
# ─────────────────────────────────────────────────────────────

class ParkStatsResponse(BaseModel):
    nom:                str = Field(..., example="Parc National de Taï")
    hectares_surveilles: int = Field(..., example=453000)
    perte_ha:           int = Field(..., example=1200)
    etat:               str = Field(..., description="Stable, Alerte, ou Critique", example="Stable")

    model_config = ConfigDict(from_attributes=True)

class YearlyStatsResponse(BaseModel):
    annee:                    int = Field(..., example=2023)
    hectares_surveilles_total: int = Field(..., example=2450000)
    perte_foret_ha_total:     int = Field(..., example=32000)
    parcs_nationaux:          List[ParkStatsResponse]

    model_config = ConfigDict(from_attributes=True)
