"""
Comprehensive wildlife species data for database initialization.
Contains 50+ species across multiple categories.
"""

SPECIES_DATA = [
    # MAMMALS - Common North American Wildlife
    {
        "name": "White-tailed Deer",
        "scientific_name": "Odocoileus virginianus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Most widespread deer species in North America",
        "typical_habitat": "Forests, grasslands, suburban areas",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "Red Fox",
        "scientific_name": "Vulpes vulpes",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Adaptable canid with distinctive red coat",
        "typical_habitat": "Woodlands, grasslands, urban areas",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "American Black Bear",
        "scientific_name": "Ursus americanus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Most common bear species in North America",
        "typical_habitat": "Forests, mountains",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Raccoon",
        "scientific_name": "Procyon lotor",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Highly adaptable omnivore with distinctive mask",
        "typical_habitat": "Forests, wetlands, urban areas",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "Coyote",
        "scientific_name": "Canis latrans",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Adaptable wild canid found across North America",
        "typical_habitat": "Prairies, forests, urban areas",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "Gray Wolf",
        "scientific_name": "Canis lupus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Largest wild canid, apex predator",
        "typical_habitat": "Forests, tundra, grasslands",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "Bobcat",
        "scientific_name": "Lynx rufus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Medium-sized wild cat with spotted coat",
        "typical_habitat": "Forests, swamps, deserts",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "Mountain Lion",
        "scientific_name": "Puma concolor",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Large solitary cat, also called cougar or puma",
        "typical_habitat": "Mountains, forests, deserts",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "Elk",
        "scientific_name": "Cervus canadensis",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Large deer species with impressive antlers",
        "typical_habitat": "Forests, mountains, grasslands",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "Moose",
        "scientific_name": "Alces alces",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Largest deer species in the world",
        "typical_habitat": "Forests, wetlands",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "North American Beaver",
        "scientific_name": "Castor canadensis",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Semi-aquatic rodent, ecosystem engineer",
        "typical_habitat": "Rivers, streams, ponds",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "River Otter",
        "scientific_name": "Lontra canadensis",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Playful semi-aquatic mammal",
        "typical_habitat": "Rivers, lakes, coastal areas",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Striped Skunk",
        "scientific_name": "Mephitis mephitis",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Distinctive black and white omnivore",
        "typical_habitat": "Forests, grasslands, urban areas",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "Virginia Opossum",
        "scientific_name": "Didelphis virginiana",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Only marsupial native to North America",
        "typical_habitat": "Forests, wetlands, urban areas",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "Eastern Gray Squirrel",
        "scientific_name": "Sciurus carolinensis",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Common tree squirrel in eastern North America",
        "typical_habitat": "Forests, parks, urban areas",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Eastern Cottontail",
        "scientific_name": "Sylvilagus floridanus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Common rabbit species in North America",
        "typical_habitat": "Fields, meadows, forests",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "American Badger",
        "scientific_name": "Taxidea taxus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Powerful burrowing carnivore",
        "typical_habitat": "Grasslands, prairies",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "American Marten",
        "scientific_name": "Martes americana",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Agile tree-dwelling mustelid",
        "typical_habitat": "Coniferous forests",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "Fisher",
        "scientific_name": "Pekania pennanti",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Large forest-dwelling mustelid",
        "typical_habitat": "Dense forests",
        "activity_pattern": "Crepuscular"
    },
    {
        "name": "Snowshoe Hare",
        "scientific_name": "Lepus americanus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Hare with seasonal coat color change",
        "typical_habitat": "Boreal forests, tundra",
        "activity_pattern": "Crepuscular"
    },
    
    # BIRDS - Common North American Birds
    {
        "name": "Bald Eagle",
        "scientific_name": "Haliaeetus leucocephalus",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "National bird of the United States",
        "typical_habitat": "Near water, forests, coasts",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Red-tailed Hawk",
        "scientific_name": "Buteo jamaicensis",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Most common hawk in North America",
        "typical_habitat": "Open country, woodlands",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Great Horned Owl",
        "scientific_name": "Bubo virginianus",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Large powerful owl with ear tufts",
        "typical_habitat": "Forests, deserts, urban areas",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "American Crow",
        "scientific_name": "Corvus brachyrhynchos",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Highly intelligent and adaptable bird",
        "typical_habitat": "Varied, including urban areas",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Common Raven",
        "scientific_name": "Corvus corax",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Largest songbird, highly intelligent",
        "typical_habitat": "Mountains, forests, coasts",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Wild Turkey",
        "scientific_name": "Meleagris gallopavo",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Large ground-dwelling bird",
        "typical_habitat": "Forests, grasslands",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Canada Goose",
        "scientific_name": "Branta canadensis",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Common waterfowl with distinctive honk",
        "typical_habitat": "Lakes, ponds, grasslands",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Mallard Duck",
        "scientific_name": "Anas platyrhynchos",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Most common duck species worldwide",
        "typical_habitat": "Wetlands, ponds, urban parks",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Great Blue Heron",
        "scientific_name": "Ardea herodias",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Large wading bird",
        "typical_habitat": "Wetlands, shorelines",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Osprey",
        "scientific_name": "Pandion haliaetus",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Fish-eating raptor",
        "typical_habitat": "Near water bodies",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Northern Cardinal",
        "scientific_name": "Cardinalis cardinalis",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Bright red songbird",
        "typical_habitat": "Woodlands, gardens, shrublands",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Blue Jay",
        "scientific_name": "Cyanocitta cristata",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Intelligent corvid with blue plumage",
        "typical_habitat": "Forests, suburban areas",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "American Robin",
        "scientific_name": "Turdus migratorius",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Common migratory songbird",
        "typical_habitat": "Lawns, gardens, forests",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Barn Owl",
        "scientific_name": "Tyto alba",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Heart-faced owl, excellent hunter",
        "typical_habitat": "Grasslands, farmland",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "Peregrine Falcon",
        "scientific_name": "Falco peregrinus",
        "category": "Bird",
        "conservation_status": "Least Concern",
        "description": "Fastest bird in the world",
        "typical_habitat": "Cliffs, urban areas",
        "activity_pattern": "Diurnal"
    },
    
    # REPTILES
    {
        "name": "Eastern Box Turtle",
        "scientific_name": "Terrapene carolina",
        "category": "Reptile",
        "conservation_status": "Vulnerable",
        "description": "Land-dwelling turtle with hinged shell",
        "typical_habitat": "Forests, grasslands",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Painted Turtle",
        "scientific_name": "Chrysemys picta",
        "category": "Reptile",
        "conservation_status": "Least Concern",
        "description": "Colorful aquatic turtle",
        "typical_habitat": "Ponds, lakes, slow rivers",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Common Snapping Turtle",
        "scientific_name": "Chelydra serpentina",
        "category": "Reptile",
        "conservation_status": "Least Concern",
        "description": "Large freshwater turtle with powerful jaws",
        "typical_habitat": "Freshwater habitats",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Eastern Garter Snake",
        "scientific_name": "Thamnophis sirtalis",
        "category": "Reptile",
        "conservation_status": "Least Concern",
        "description": "Common harmless snake",
        "typical_habitat": "Varied, near water",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Black Rat Snake",
        "scientific_name": "Pantherophis obsoletus",
        "category": "Reptile",
        "conservation_status": "Least Concern",
        "description": "Large non-venomous constrictor",
        "typical_habitat": "Forests, farmland",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "American Alligator",
        "scientific_name": "Alligator mississippiensis",
        "category": "Reptile",
        "conservation_status": "Least Concern",
        "description": "Large freshwater crocodilian",
        "typical_habitat": "Swamps, rivers, lakes",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Five-lined Skink",
        "scientific_name": "Plestiodon fasciatus",
        "category": "Reptile",
        "conservation_status": "Least Concern",
        "description": "Small lizard with distinctive stripes",
        "typical_habitat": "Woodlands, forest edges",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Green Anole",
        "scientific_name": "Anolis carolinensis",
        "category": "Reptile",
        "conservation_status": "Least Concern",
        "description": "Small color-changing lizard",
        "typical_habitat": "Trees, shrubs",
        "activity_pattern": "Diurnal"
    },
    
    # AMPHIBIANS
    {
        "name": "American Bullfrog",
        "scientific_name": "Lithobates catesbeianus",
        "category": "Amphibian",
        "conservation_status": "Least Concern",
        "description": "Largest frog in North America",
        "typical_habitat": "Ponds, lakes, swamps",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "Green Frog",
        "scientific_name": "Lithobates clamitans",
        "category": "Amphibian",
        "conservation_status": "Least Concern",
        "description": "Common frog with green coloration",
        "typical_habitat": "Ponds, streams, wetlands",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Wood Frog",
        "scientific_name": "Lithobates sylvaticus",
        "category": "Amphibian",
        "conservation_status": "Least Concern",
        "description": "Freeze-tolerant frog",
        "typical_habitat": "Forests, vernal pools",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Spotted Salamander",
        "scientific_name": "Ambystoma maculatum",
        "category": "Amphibian",
        "conservation_status": "Least Concern",
        "description": "Large salamander with yellow spots",
        "typical_habitat": "Deciduous forests",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "Eastern Newt",
        "scientific_name": "Notophthalmus viridescens",
        "category": "Amphibian",
        "conservation_status": "Least Concern",
        "description": "Small salamander with complex life cycle",
        "typical_habitat": "Ponds, forests",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "American Toad",
        "scientific_name": "Anaxyrus americanus",
        "category": "Amphibian",
        "conservation_status": "Least Concern",
        "description": "Common toad with warty skin",
        "typical_habitat": "Gardens, forests, fields",
        "activity_pattern": "Nocturnal"
    },
    
    # OTHER WILDLIFE
    {
        "name": "Armadillo",
        "scientific_name": "Dasypus novemcinctus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Armored mammal expanding northward",
        "typical_habitat": "Grasslands, forests",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "Porcupine",
        "scientific_name": "Erethizon dorsatum",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Large rodent with defensive quills",
        "typical_habitat": "Forests",
        "activity_pattern": "Nocturnal"
    },
    {
        "name": "Groundhog",
        "scientific_name": "Marmota monax",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Large ground squirrel, also called woodchuck",
        "typical_habitat": "Fields, meadows, woodlands",
        "activity_pattern": "Diurnal"
    },
    {
        "name": "Muskrat",
        "scientific_name": "Ondatra zibethicus",
        "category": "Mammal",
        "conservation_status": "Least Concern",
        "description": "Semi-aquatic rodent",
        "typical_habitat": "Wetlands, ponds, rivers",
        "activity_pattern": "Crepuscular"
    },
]

import torch
from pathlib import Path
import os

def _inject_dynamic_species():
    """Inject the expanded 107 species names from the trained classifier checkpoint."""
    try:
        project_root = Path(__file__).parent.parent.parent
        ckpt_path = project_root / "data" / "models" / "expanded_classifier_best.pt"
        
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            if 'classes' in ckpt:
                loaded_classes = ckpt['classes']
                
                # Check existing names
                existing_names = set([s['name'].lower() for s in SPECIES_DATA])
                
                for cls_name in loaded_classes:
                    if cls_name.lower() not in existing_names:
                        # Append a generic entry for the database
                        SPECIES_DATA.append({
                            "name": cls_name.title(),
                            "scientific_name": f"Unknown {cls_name}",
                            "category": "Wildlife",
                            "conservation_status": "Unknown",
                            "description": f"Auto-discovered species: {cls_name}",
                            "typical_habitat": "Varied",
                            "activity_pattern": "Unknown"
                        })
                print(f"Dynamically injected species from model. Total database count is now {len(SPECIES_DATA)}")
    except Exception as e:
        print(f"Could not load dynamic species: {e}")

# Inject expanded model species
_inject_dynamic_species()


def get_species_count():
    """Return the total number of species in the dataset."""
    return len(SPECIES_DATA)


def get_species_by_category():
    """Return species grouped by category."""
    categories = {}
    for species in SPECIES_DATA:
        category = species["category"]
        if category not in categories:
            categories[category] = []
        categories[category].append(species)
    return categories


def get_category_counts():
    """Return count of species per category."""
    categories = get_species_by_category()
    return {cat: len(species_list) for cat, species_list in categories.items()}
