"""
Launch script for the Wildlife Monitoring GUI application.
Automatically initializes the database with 55+ preloaded species.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def initialize_database():
    """Initialize database with preloaded species if not already done."""
    from src.database import init_database, DatabaseManager
    
    db_path = Path("data/wildlife_monitoring.db")
    
    # Check if database exists and has data
    if db_path.exists():
        db = DatabaseManager()
        species = db.get_all_species()
        if len(species) >= 50:
            print(f"[OK] Database already initialized with {len(species)} species")
            return
    
    # Initialize database with comprehensive species data
    print("Initializing wildlife species database...")
    try:
        db = init_database()
        species = db.get_all_species()
        print(f"[OK] Database initialized successfully with {len(species)} species!")
        print("  - Mammals, Birds, Reptiles, Amphibians and more")
    except Exception as e:
        print(f"[WARNING] Database initialization encountered an issue: {e}")
        print("  The application will still run, but some features may be limited.")

if __name__ == "__main__":
    # Initialize database before starting GUI
    initialize_database()
    
    # Launch GUI
    from src.gui import main
    main()
