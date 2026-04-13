import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv

load_dotenv()

# Par défaut on tombe sur SQLite en cas d'absence de la variable Neon.
# L'utilisateur devra modifier son .env avec son URL Neon : postgresql://user:pass@ep-hostname.region.aws.neon.tech/dbname?sslmode=require
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./siade_local.db")

# Pour SQLite on doit ajouter "check_same_thread": False. Pour PostgreSQL on ignore ce paramètre.
connect_args = {"check_same_thread": False} if SQLALCHEMY_DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args=connect_args
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
