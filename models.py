from sqlalchemy import Column, Integer, String, Float, Boolean, ForeignKey
from sqlalchemy.orm import relationship
from database import Base

class ZoneHistory(Base):
    __tablename__ = "zone_history"

    id = Column(Integer, primary_key=True, index=True)
    zone_id = Column(String, unique=True, index=True)
    state = Column(String, default="Inconnu")
    last_confidence = Column(Float, nullable=True)

class YearlyStats(Base):
    __tablename__ = "yearly_stats"

    id = Column(Integer, primary_key=True, index=True)
    annee = Column(Integer, unique=True, index=True)
    hectares_surveilles_total = Column(Integer)
    perte_foret_ha_total = Column(Integer)
    
    # Relation avec les parcs
    parcs_nationaux = relationship("ParkStats", back_populates="annee_stat", cascade="all, delete-orphan")

class ParkStats(Base):
    __tablename__ = "park_stats"

    id = Column(Integer, primary_key=True, index=True)
    yearly_stats_id = Column(Integer, ForeignKey("yearly_stats.id"))
    nom = Column(String)
    hectares_surveilles = Column(Integer)
    perte_ha = Column(Integer)
    etat = Column(String) # Stable, Alerte, Critique
    
    annee_stat = relationship("YearlyStats", back_populates="parcs_nationaux")
