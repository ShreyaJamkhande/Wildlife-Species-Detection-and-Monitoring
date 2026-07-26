"""
Database models for wildlife monitoring system.
Uses SQLAlchemy ORM for database operations.
"""

from datetime import datetime
from pathlib import Path
from typing import List, Optional
import sqlalchemy as sa
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

from ..utils import get_logger, get_config

logger = get_logger(__name__)

Base = declarative_base()


class Species(Base):
    """Species catalog table."""
    __tablename__ = 'species'
    
    id = Column(Integer, primary_key=True)
    name = Column(String(100), unique=True, nullable=False)
    scientific_name = Column(String(100))
    category = Column(String(50))  # Mammal, Bird, Reptile, Amphibian, etc.
    conservation_status = Column(String(50))
    description = Column(Text)
    typical_habitat = Column(String(200))
    activity_pattern = Column(String(50))  # Diurnal, Nocturnal, Crepuscular
    created_at = Column(DateTime, default=datetime.utcnow)
    
    detections = relationship("Detection", back_populates="species")
    
    def __repr__(self):
        return f"<Species(name='{self.name}', category='{self.category}')>"


class Detection(Base):
    """Detection records table."""
    __tablename__ = 'detections'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    species_id = Column(Integer, ForeignKey('species.id'),nullable=False)
    confidence = Column(Float, nullable=False)
    
    bbox_x1 = Column(Float, nullable=False)
    bbox_y1 = Column(Float, nullable=False)
    bbox_x2 = Column(Float, nullable=False)
    bbox_y2 = Column(Float, nullable=False)
    
    image_path = Column(String(255))
    video_path = Column(String(255))
    frame_number = Column(Integer)
    
    species = relationship("Species", back_populates="detections")
    tracks = relationship("Track", back_populates="detection")
    
    def __repr__(self):
        return f"<Detection(species_id={self.species_id}, conf={self.confidence:.2f})>"


class Track(Base):
    """Tracking records table."""
    __tablename__ = 'tracks'
    
    id = Column(Integer, primary_key=True)
    track_id = Column(Integer, nullable=False)
    detection_id = Column(Integer, ForeignKey('detections.id'), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    position_x = Column(Float, nullable=False)
    position_y = Column(Float, nullable=False)
    velocity_x = Column(Float, default=0.0)
    velocity_y = Column(Float, default=0.0)
    
    detection = relationship("Detection", back_populates="tracks")
    
    def __repr__(self):
        return f"<Track(track_id={self.track_id})>"


class DatabaseManager:
    """Database manager for wildlife monitoring system."""
    
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            config = get_config()
            db_config = config.get('model_config', 'database')
            db_path = db_config.get('path', './data/wildlife_monitoring.db')
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.engine = create_engine(f'sqlite:///{self.db_path}')
        self.Session = sessionmaker(bind=self.engine)
        
        logger.info(f"Database: {self.db_path}")
    
    def create_tables(self):
        Base.metadata.create_all(self.engine)
        logger.info("Tables created")
    
    def get_session(self):
        return self.Session()
    
    def add_species(self, name: str, scientific_name: str = None, 
                    category: str = None, conservation_status: str = None, 
                    description: str = None, typical_habitat: str = None,
                    activity_pattern: str = None) -> Species:
        """Add a species to the database."""
        session = self.get_session()
        try:
            existing = session.query(Species).filter_by(name=name).first()
            if existing:
                return existing
            
            species = Species(
                name=name,
                scientific_name=scientific_name,
                category=category,
                conservation_status=conservation_status,
                description=description,
                typical_habitat=typical_habitat,
                activity_pattern=activity_pattern
            )
            
            session.add(species)
            session.commit()
            logger.info(f"Added species: {name} ({category})")
            return species
        finally:
            session.close()
    
    def get_all_species(self) -> List[Species]:
        session = self.get_session()
        try:
            return session.query(Species).all()
        finally:
            session.close()


def init_database(db_path: str = None):
    """Initialize database and preload comprehensive species data."""
    from .init_species_data import SPECIES_DATA, get_category_counts
    
    db = DatabaseManager(db_path)
    db.create_tables()
    
    # Load comprehensive species data
    logger.info("Loading species database...")
    for species_data in SPECIES_DATA:
        db.add_species(
            name=species_data["name"],
            scientific_name=species_data["scientific_name"],
            category=species_data["category"],
            conservation_status=species_data["conservation_status"],
            description=species_data["description"],
            typical_habitat=species_data["typical_habitat"],
            activity_pattern=species_data["activity_pattern"]
        )
    
    # Log statistics
    category_counts = get_category_counts()
    total = sum(category_counts.values())
    logger.info(f"Database initialized with {total} species:")
    for category, count in category_counts.items():
        logger.info(f"  - {category}: {count}")
    
    return db
