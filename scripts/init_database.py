"""
Script to initialize the database.
Creates tables and populates with sample species data.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.database import init_database
from src.utils import get_logger

logger = get_logger(__name__)


if __name__ == "__main__":
    print("=" * 60)
    print("Wildlife Monitoring System - Database Initialization")
    print("=" * 60)
    print()
    
    # Initialize database
    init_database()
    
    print("\n✅ Database initialized successfully!")
    print("   Location: ./data/wildlife_monitoring.db")
    print("\nSample species added:")
    print("  - Deer (White-tailed)")
    print("  - Fox (Red)")
    print("  - Bear (Black Bear)")
    print()
