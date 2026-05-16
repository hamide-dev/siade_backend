from sqlalchemy import Column, Integer, String, Float, Boolean, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from database import Base

class ZoneHistory(Base):
    """Dernier état connu de chaque zone (1 ligne par zone_id)."""
    __tablename__ = "zone_history"

    id               = Column(Integer, primary_key=True, index=True)
    zone_id          = Column(String, unique=True, index=True)
    state            = Column(String, default="Inconnu")
    last_confidence  = Column(Float, nullable=True)
    updated_at       = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    # Relation vers le journal détaillé
    logs = relationship("ZoneDetectionLog", back_populates="zone", cascade="all, delete-orphan", order_by="ZoneDetectionLog.detected_at.desc()")


class ZoneDetectionLog(Base):
    """Journal complet : chaque analyse IA crée une ligne ici."""
    __tablename__ = "zone_detection_log"

    id              = Column(Integer, primary_key=True, index=True)
    zone_id         = Column(String, ForeignKey("zone_history.zone_id"), index=True)
    filename        = Column(String, nullable=True)
    prediction      = Column(String)           # "Intacte" | "Déforestée"
    previous_state  = Column(String)           # état avant cette analyse
    score           = Column(Float)            # probabilité brute (0-1)
    confidence      = Column(Float)            # niveau de confiance (0-100)
    margin_error    = Column(Float)
    interval_95_low = Column(Float)
    interval_95_high= Column(Float)
    alert           = Column(Boolean, default=False)
    detected_at     = Column(DateTime(timezone=True), server_default=func.now())

    zone = relationship("ZoneHistory", back_populates="logs")


class YearlyStats(Base):
    __tablename__ = "yearly_stats"

    id                        = Column(Integer, primary_key=True, index=True)
    annee                     = Column(Integer, unique=True, index=True)
    hectares_surveilles_total = Column(Integer)
    perte_foret_ha_total      = Column(Integer)

    parcs_nationaux = relationship("ParkStats", back_populates="annee_stat", cascade="all, delete-orphan")


class ParkStats(Base):
    __tablename__ = "park_stats"

    id                  = Column(Integer, primary_key=True, index=True)
    yearly_stats_id     = Column(Integer, ForeignKey("yearly_stats.id"))
    nom                 = Column(String)
    hectares_surveilles = Column(Integer)
    perte_ha            = Column(Integer)
    etat                = Column(String)   # Stable | Alerte | Critique

    annee_stat = relationship("YearlyStats", back_populates="parcs_nationaux")
