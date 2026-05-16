import os
import io
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b4
from fastapi import FastAPI, UploadFile, HTTPException, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List
from PIL import Image

import models
import schemas
from database import engine, get_db, SessionLocal
from schemas import AllZonesResponse
from sqlalchemy import text

# ── Migration sécurisée : ajoute les colonnes manquantes sans détruire les données ──
def run_safe_migrations():
    """
    Ajoute les nouvelles colonnes aux tables existantes si elles n'existent pas encore.
    Évite l'erreur 'column does not exist' au lieu d'utiliser Alembic.
    """
    migrations = [
        # Colonne updated_at sur zone_history
        """
        DO $$ BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name='zone_history' AND column_name='updated_at'
            ) THEN
                ALTER TABLE zone_history ADD COLUMN updated_at TIMESTAMPTZ DEFAULT NOW();
            END IF;
        END $$;
        """,
    ]
    with engine.connect() as conn:
        for stmt in migrations:
            try:
                conn.execute(text(stmt))
                conn.commit()
            except Exception as e:
                print(f"[MIGRATION] Ignoré (peut-être SQLite ou déjà appliqué) : {e}")

# ── Initialisation de la Base de Données ───────────────────────────────────
run_safe_migrations()          # ← ajoute les colonnes manquantes AVANT create_all
models.Base.metadata.create_all(bind=engine)  # ← crée les nouvelles tables (zone_detection_log)


# ── Configuration de l'IA ──────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "checkpoints/best_model_deforestation.pth"

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def build_model(num_classes=1):
    model = efficientnet_b4(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes)
    )
    return model

model = build_model().to(DEVICE)
if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[OK] Modèle IA chargé depuis {MODEL_PATH}")
else:
    print(f"[WARNING] Modèle introuvable : {MODEL_PATH}")

model.eval()

def predict_zone(model, image_tensor, device, n_mc_samples=50):
    model.eval()
    image_tensor = image_tensor.unsqueeze(0).to(device) if image_tensor.dim() == 3 else image_tensor.to(device)

    def enable_dropout(m):
        if isinstance(m, nn.Dropout): m.train()

    model.apply(enable_dropout)
    probs = []
    with torch.no_grad():
        for _ in range(n_mc_samples):
            output = torch.sigmoid(model(image_tensor))
            probs.append(output.item())

    score = float(torch.tensor(probs).mean())
    margin = float(torch.tensor(probs).std() * 1.96)
    lower = max(0.0, score - margin)
    upper = min(1.0, score + margin)
    predicted_class = 1 if score >= 0.5 else 0
    confidence = abs(score - 0.5) * 2
    label = "Déforestée" if predicted_class == 1 else "Intacte"

    return {
        "score": round(score, 4),
        "prediction": label,
        "confidence": round(confidence * 100, 1),
        "margin_error": round(margin, 4),
        "interval_95": [round(lower, 4), round(upper, 4)],
        "n_samples": n_mc_samples,
    }


# ── Application FastAPI ──────────────────────────────────────────────────
app = FastAPI(
    title="SIADE - Détection de Déforestation",
    description="API reliée à PostgreSQL (Neon) avec un modèle EfficientNet-B4.",
    version="2.0.0",
)

# Configuration CORS pour autoriser toutes les origines
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def seed_database():
    """Remplit la BDD avec les statistiques de la Côte d'Ivoire si elle est vide."""
    db = SessionLocal()
    # Si la base est vierge (aucune stat)
    if db.query(models.YearlyStats).count() == 0:
        print("[SEEDS] Peuplement de la base de données avec les statistiques 2023-2025...")
        
        stats_2023 = models.YearlyStats(
            annee=2023, hectares_surveilles_total=4350000, perte_foret_ha_total=38500
        )
        stats_2024 = models.YearlyStats(
            annee=2024, hectares_surveilles_total=4500000, perte_foret_ha_total=24000
        )
        stats_2025 = models.YearlyStats(
            annee=2025, hectares_surveilles_total=4600000, perte_foret_ha_total=11200
        )
        db.add_all([stats_2023, stats_2024, stats_2025])
        db.commit()

        # Parcs 2023
        db.add_all([
            models.ParkStats(yearly_stats_id=stats_2023.id, nom="Parc National de Taï", hectares_surveilles=453000, perte_ha=980, etat="Alerte"),
            models.ParkStats(yearly_stats_id=stats_2023.id, nom="Parc National de la Comoé", hectares_surveilles=1149000, perte_ha=450, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2023.id, nom="Parc National de la Marahoué", hectares_surveilles=101000, perte_ha=5400, etat="Critique"),
            models.ParkStats(yearly_stats_id=stats_2023.id, nom="Parc National du Banco", hectares_surveilles=3474, perte_ha=10, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2023.id, nom="Parc National du Mont Péko", hectares_surveilles=34000, perte_ha=1800, etat="Critique"),
            models.ParkStats(yearly_stats_id=stats_2023.id, nom="Parc National d'Azagny", hectares_surveilles=19400, perte_ha=80, etat="Stable")
        ])
        
        # Parcs 2024
        db.add_all([
            models.ParkStats(yearly_stats_id=stats_2024.id, nom="Parc National de Taï", hectares_surveilles=453000, perte_ha=500, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2024.id, nom="Parc National de la Comoé", hectares_surveilles=1149000, perte_ha=300, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2024.id, nom="Parc National de la Marahoué", hectares_surveilles=101000, perte_ha=2100, etat="Alerte"),
            models.ParkStats(yearly_stats_id=stats_2024.id, nom="Parc National du Banco", hectares_surveilles=3474, perte_ha=5, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2024.id, nom="Parc National du Mont Péko", hectares_surveilles=34000, perte_ha=900, etat="Alerte"),
            models.ParkStats(yearly_stats_id=stats_2024.id, nom="Parc National d'Azagny", hectares_surveilles=19400, perte_ha=50, etat="Stable")
        ])
        
        # Parcs 2025 (Estimé/Projeté)
        db.add_all([
            models.ParkStats(yearly_stats_id=stats_2025.id, nom="Parc National de Taï", hectares_surveilles=453000, perte_ha=120, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2025.id, nom="Parc National de la Comoé", hectares_surveilles=1149000, perte_ha=100, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2025.id, nom="Parc National de la Marahoué", hectares_surveilles=101000, perte_ha=600, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2025.id, nom="Parc National du Banco", hectares_surveilles=3474, perte_ha=2, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2025.id, nom="Parc National du Mont Péko", hectares_surveilles=34000, perte_ha=300, etat="Stable"),
            models.ParkStats(yearly_stats_id=stats_2025.id, nom="Parc National d'Azagny", hectares_surveilles=19400, perte_ha=15, etat="Stable")
        ])
        
        db.commit()
    db.close()


@app.get("/")
async def root():
    return {"message": "API SIADE connectée à PostgreSQL", "status": "ok"}


@app.get("/stats/{annee}", response_model=schemas.YearlyStatsResponse, tags=["Statistiques Annuelles"])
async def get_yearly_stats(annee: int, db: Session = Depends(get_db)):
    """
    Récupère les données statistiques de la perte de forêt en Côte d'Ivoire par année (2023, 2024, 2025).
    Retourne le total des hectares surveillés et une répartition détaillée par Parcs Nationaux.
    """
    stats = db.query(models.YearlyStats).filter(models.YearlyStats.annee == annee).first()
    if not stats:
        raise HTTPException(status_code=404, detail="Statistiques introuvables pour cette année.")
    return stats


@app.post("/predict", response_model=schemas.PredictionResultItem, tags=["Inférence IA"])
async def predict(
    file: UploadFile, 
    zone_id: str = "default_zone", 
    db: Session = Depends(get_db)
):
    """
    Analyse d'une seule image et mise à jour de l'état dans la BDD PostgreSQL.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Fichier image requis.")

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = val_test_transform(image)
    result = predict_zone(model, tensor, DEVICE)

    # Logique de Surveillance DB
    zone = db.query(models.ZoneHistory).filter(models.ZoneHistory.zone_id == zone_id).first()
    old_state = zone.state if zone else "Intacte"
    new_state = result["prediction"]

    alert = (old_state == "Intacte" and new_state == "Déforestée")

    if zone:
        zone.state = new_state
        zone.last_confidence = result["confidence"]
    else:
        new_zone = models.ZoneHistory(zone_id=zone_id, state=new_state, last_confidence=result["confidence"])
        db.add(new_zone)
    
    # ── Écriture dans le journal ZoneDetectionLog ────────────────────────────
    log_entry = models.ZoneDetectionLog(
        zone_id          = zone_id,
        filename         = file.filename,
        prediction       = new_state,
        previous_state   = old_state,
        score            = result["score"],
        confidence       = result["confidence"],
        margin_error     = result["margin_error"],
        interval_95_low  = result["interval_95"][0],
        interval_95_high = result["interval_95"][1],
        alert            = alert,
    )
    db.add(log_entry)
    db.commit()

    result.update({
        "zone_id":        zone_id,
        "filename":       file.filename,
        "previous_state": old_state,
        "alert":          alert
    })
    return result


@app.post("/predict_batch", response_model=schemas.BatchPredictionResponse, tags=["Inférence IA"])
async def predict_batch(
    files: List[UploadFile] = File(...), 
    zone_ids: List[str] = Form(...),
    db: Session = Depends(get_db)
):
    """
    Analyse un lot d'images. Mets à jour simultanément la base de données.
    """
    if len(files) != len(zone_ids):
        if len(zone_ids) == 1:
            zone_ids = [zone_ids[0]] * len(files)
        else:
            raise HTTPException(status_code=400, detail="Mismatch images/zones")

    results = []

    # ── Optimisation : Récupérer toutes les zones existantes en UN SEUL appel ──
    existing_zones = {z.zone_id: z for z in db.query(models.ZoneHistory).filter(models.ZoneHistory.zone_id.in_(zone_ids)).all()}

    for file, zone_id in zip(files, zone_ids):
        if not file.content_type or not file.content_type.startswith("image/"):
            continue

        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = val_test_transform(image)
        result = predict_zone(model, tensor, DEVICE)

        # Récupération depuis la map optimisée
        zone = existing_zones.get(zone_id)
        old_state = zone.state if zone else "Intacte"
        new_state = result["prediction"]

        alert = (old_state == "Intacte" and new_state == "Déforestée")

        if zone:
            zone.state = new_state
            zone.last_confidence = result["confidence"]
        else:
            new_zone = models.ZoneHistory(zone_id=zone_id, state=new_state, last_confidence=result["confidence"])
            db.add(new_zone)
            existing_zones[zone_id] = new_zone # éviter les doublons si même zone_id dans batch
        
        log_entry = models.ZoneDetectionLog(
            zone_id          = zone_id,
            filename         = file.filename,
            prediction       = new_state,
            previous_state   = old_state,
            score            = result["score"],
            confidence       = result["confidence"],
            margin_error     = result["margin_error"],
            interval_95_low  = result["interval_95"][0],
            interval_95_high = result["interval_95"][1],
            alert            = alert,
        )
        db.add(log_entry)

        result.update({
            "zone_id": zone_id,
            "filename": file.filename,
            "previous_state": old_state,
            "alert": alert
        })
        results.append(result)

    db.commit()
    return {"results": results}


@app.get("/zones", response_model=schemas.AllZonesResponse, tags=["Historique Zones"])
async def get_all_zones(db: Session = Depends(get_db)):
    """
    Retourne toutes les zones suivies avec leur historique complet de détections.
    Utilisé par le frontend pour pré-charger l'historique au démarrage.
    """
    zones = db.query(models.ZoneHistory).all()
    total_detections = db.query(models.ZoneDetectionLog).count()
    return {
        "total_zones":      len(zones),
        "total_detections": total_detections,
        "zones":            zones,
    }


@app.get("/zones/{zone_id}", response_model=schemas.ZoneHistoryResponse, tags=["Historique Zones"])
async def get_zone_detail(zone_id: str, db: Session = Depends(get_db)):
    """
    Retourne le détail et l'historique complet d'une zone spécifique.
    """
    zone = db.query(models.ZoneHistory).filter(models.ZoneHistory.zone_id == zone_id).first()
    if not zone:
        raise HTTPException(status_code=404, detail=f"Zone '{zone_id}' introuvable.")
    return zone