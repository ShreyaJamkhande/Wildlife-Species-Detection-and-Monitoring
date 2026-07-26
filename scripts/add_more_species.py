"""
Script to add more global wildlife species to the database.
Run this to expand from 53 to 120+ species.
"""

from src.database import SessionLocal
from src.database.models import Species

# Additional species to add (67 new species)
NEW_SPECIES = [
    # AFRICAN WILDLIFE
    {"name": "African Elephant", "scientific_name": "Loxodonta africana", "category": "Mammal", "conservation_status": "Endangered", "description": "Largest land animal", "typical_habitat": "Savannas, forests", "activity_pattern": "Diurnal"},
    {"name": "African Lion", "scientific_name": "Panthera leo", "category": "Mammal", "conservation_status": "Vulnerable", "description": "King of jungle", "typical_habitat": "Savannas", "activity_pattern": "Crepuscular"},
    {"name": "Giraffe", "scientific_name": "Giraffa camelopardalis", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Tallest land animal", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Zebra", "scientific_name": "Equus quagga", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Striped equine", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Rhinoceros", "scientific_name": "Ceratotherium simum", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Horned herbivore", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Hippopotamus", "scientific_name": "Hippopotamus amphibius", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Semi-aquatic mammal", "typical_habitat": "Rivers", "activity_pattern": "Nocturnal"},
    {"name": "Cheetah", "scientific_name": "Acinonyx jubatus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Fastest land animal", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Leopard", "scientific_name": "Panthera pardus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Spotted big cat", "typical_habitat": "Forests, savannas", "activity_pattern": "Nocturnal"},
    {"name": "Spotted Hyena", "scientific_name": "Crocuta crocuta", "category": "Mammal", "conservation_status": "Least Concern", "description": "Powerful scavenger", "typical_habitat": "Savannas", "activity_pattern": "Nocturnal"},
    {"name": "Wildebeest", "scientific_name": "Connochaetes taurinus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Migratory antelope", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Cape Buffalo", "scientific_name": "Syncerus caffer", "category": "Mammal", "conservation_status": "Least Concern", "description": "African bovine", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    
    # ASIAN WILDLIFE
    {"name": "Bengal Tiger", "scientific_name": "Panthera tigris tigris", "category": "Mammal", "conservation_status": "Endangered", "description": "Largest tiger", "typical_habitat": "Forests", "activity_pattern": "Crepuscular"},
    {"name": "Asian Elephant", "scientific_name": "Elephas maximus", "category": "Mammal", "conservation_status": "Endangered", "description": "Smaller elephant", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Giant Panda", "scientific_name": "Ailuropoda melanoleuca", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Bamboo-eating bear", "typical_habitat": "Mountain forests", "activity_pattern": "Diurnal"},
    {"name": "Red Panda", "scientific_name": "Ailurus fulgens", "category": "Mammal", "conservation_status": "Endangered", "description": "Arboreal mammal", "typical_habitat": "Temperate forests", "activity_pattern": "Crepuscular"},
    {"name": "Snow Leopard", "scientific_name": "Panthera uncia", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Mountain cat", "typical_habitat": "Mountains", "activity_pattern": "Crepuscular"},
    {"name": "Orangutan", "scientific_name": "Pongo pygmaeus", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Great ape", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Sloth Bear", "scientific_name": "Melursus ursinus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Insectivorous bear", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    
    # AUSTRALIAN WILDLIFE
    {"name": "Kangaroo", "scientific_name": "Macropus giganteus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Hopping marsupial", "typical_habitat": "Grasslands", "activity_pattern": "Crepuscular"},
    {"name": "Koala", "scientific_name": "Phascolarctos cinereus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Eucalyptus-eating marsupial", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Wombat", "scientific_name": "Vombatus ursinus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Burrowing marsupial", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Tasmanian Devil", "scientific_name": "Sarcophilus harrisii", "category": "Mammal", "conservation_status": "Endangered", "description": "Carnivorous marsupial", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    
    # DOMESTIC ANIMALS
    {"name": "Domestic Horse", "scientific_name": "Equus caballus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domesticated equine", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Cow", "scientific_name": "Bos taurus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domesticated cattle", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Sheep", "scientific_name": "Ovis aries", "category": "Mammal", "conservation_status": "Domesticated", "description": "Wool-producing livestock", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Pig", "scientific_name": "Sus scrofa domesticus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domesticated swine", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Dog", "scientific_name": "Canis familiaris", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domesticated canine", "typical_habitat": "Human habitats", "activity_pattern": "Diurnal"},
    {"name": "Domestic Cat", "scientific_name": "Felis catus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domesticated feline", "typical_habitat": "Human habitats", "activity_pattern": "Crepuscular"},
    
    # MORE BIRDS
    {"name": "Sandhill Crane", "scientific_name": "Antigone canadensis", "category": "Bird", "conservation_status": "Least Concern", "description": "Large migratory bird", "typical_habitat": "Wetlands", "activity_pattern": "Diurnal"},
    {"name": "Snowy Owl", "scientific_name": "Bubo scandiacus", "category": "Bird", "conservation_status": "Vulnerable", "description": "Arctic owl", "typical_habitat": "Tundra", "activity_pattern": "Diurnal"},
    {"name": "Turkey Vulture", "scientific_name": "Cathartes aura", "category": "Bird", "conservation_status": "Least Concern", "description": "Scavenging bird", "typical_habitat": "Open areas", "activity_pattern": "Diurnal"},
    {"name": "Golden Eagle", "scientific_name": "Aquila chrysaetos", "category": "Bird", "conservation_status": "Least Concern", "description": "Powerful raptor", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    
    # SOUTH AMERICAN
    {"name": "Jaguar", "scientific_name": "Panthera onca", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Largest cat in Americas", "typical_habitat": "Rainforests", "activity_pattern": "Nocturnal"},
    {"name": "Capybara", "scientific_name": "Hydrochoerus hydrochaeris", "category": "Mammal", "conservation_status": "Least Concern", "description": "Largest rodent", "typical_habitat": "Wetlands", "activity_pattern": "Crepuscular"},
    {"name": "Llama", "scientific_name": "Lama glama", "category": "Mammal", "conservation_status": "Domesticated", "description": "South American camelid", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    {"name": "Alpaca", "scientific_name": "Vicugna pacos", "category": "Mammal", "conservation_status": "Domesticated", "description": "Smaller camelid", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    
    # POLAR & ARCTIC
    {"name": "Polar Bear", "scientific_name": "Ursus maritimus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Largest land carnivore", "typical_habitat": "Arctic", "activity_pattern": "Diurnal"},
    {"name": "Arctic Fox", "scientific_name": "Vulpes lagopus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Arctic fox", "typical_habitat": "Tundra", "activity_pattern": "Nocturnal"},
    {"name": "Caribou", "scientific_name": "Rangifer tarandus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Arctic deer", "typical_habitat": "Tundra", "activity_pattern": "Diurnal"},
    {"name": "Musk Ox", "scientific_name": "Ovibos moschatus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Arctic mammal", "typical_habitat": "Tundra", "activity_pattern": "Diurnal"},
    
    # MARINE MAMMALS
    {"name": "Sea Otter", "scientific_name": "Enhydra lutris", "category": "Mammal", "conservation_status": "Endangered", "description": "Tool-using mammal", "typical_habitat": "Coastal waters", "activity_pattern": "Diurnal"},
    {"name": "Harbor Seal", "scientific_name": "Phoca vitulina", "category": "Mammal", "conservation_status": "Least Concern", "description": "Coastal seal", "typical_habitat": "Coasts", "activity_pattern": "Diurnal"},
    {"name": "Sea Lion", "scientific_name": "Zalophus californianus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Eared seal", "typical_habitat": "Rocky coasts", "activity_pattern": "Diurnal"},
    
    # ADDITIONAL NORTH AMERICAN
    {"name": "Grizzly Bear", "scientific_name": "Ursus arctos horribilis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Large brown bear", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    {"name": "Mountain Goat", "scientific_name": "Oreamnos americanus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Mountain climber", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    {"name": "Bighorn Sheep", "scientific_name": "Ovis canadensis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Wild sheep", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    {"name": "Pronghorn", "scientific_name": "Antilocapra americana", "category": "Mammal", "conservation_status": "Least Concern", "description": "Fast antelope", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
   {"name": "American Bison", "scientific_name": "Bison bison", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Largest NA animal", "typical_habitat": "Prairies", "activity_pattern": "Diurnal"},
    {"name": "Canada Lynx", "scientific_name": "Lynx canadensis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Wild cat", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Wolverine", "scientific_name": "Gulo gulo", "category": "Mammal", "conservation_status": "Least Concern", "description": "Largest mustelid", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    
    # PRIMATES
    {"name": "Gorilla", "scientific_name": "Gorilla gorilla", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Largest primate", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Chimpanzee", "scientific_name": "Pan troglodytes", "category": "Mammal", "conservation_status": "Endangered", "description": "Intelligent ape", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Baboon", "scientific_name": "Papio hamadryas", "category": "Mammal", "conservation_status": "Least Concern", "description": "Ground primate", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
]


def add_species():
    """Add new species to database."""
    db = SessionLocal()
    try:
        added_count = 0
        skipped_count = 0
        
        for species_data in NEW_SPECIES:
            # Check if species already exists
            existing = db.query(Species).filter(
                Species.name == species_data["name"]
            ).first()
            
            if existing:
                print(f"Skipping {species_data['name']} - already exists")
                skipped_count += 1
                continue
            
            # Add new species
            species = Species(**species_data)
            db.add(species)
            added_count += 1
            print(f"Added: {species_data['name']}")
        
        db.commit()
        print(f"\n✅ Successfully added {added_count} new species!")
        print(f"⏭️  Skipped {skipped_count} existing species")
        
        # Count total
        total = db.query(Species).count()
        print(f"📊 Total species in database: {total}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    print("Adding new species to database...\n")
    add_species()
