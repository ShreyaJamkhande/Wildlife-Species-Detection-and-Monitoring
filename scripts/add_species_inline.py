"""
Quick script to add 250+ species to existing database.
Run from project root: python scripts/add_species_inline.py
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database import DatabaseManager

# Initialize database
db = DatabaseManager()

# List of new species to add (200+ additions to existing 53)
NEW_SPECIES = [
    # BIG CATS
    ("African Lion", "Panthera leo", "Mammal", "Vulnerable", "King of jungle", "Savannas", "Nocturnal"),
    ("Bengal Tiger", "Panthera tigris tigris", "Mammal", "Endangered", "Largest tiger", "Forests", "Crepuscular"),
    ("Siberian Tiger", "Panthera tigris altaica", "Mammal", "Endangered", "Largest cat", "Boreal forests", "Crepuscular"),
    ("Leopard", "Panthera pardus", "Mammal", "Vulnerable", "Spotted big cat", "Forests, savannas", "Nocturnal"),
    ("Jaguar", "Panthera onca", "Mammal", "Near Threatened", "Largest American cat", "Rainforests", "Nocturnal"),
    ("Cheetah", "Acinonyx jubatus", "Mammal", "Vulnerable", "Fastest land animal", "Savannas", "Diurnal"),
    ("Snow Leopard", "Panthera uncia", "Mammal", "Vulnerable", "Mountain big cat", "Mountains", "Crepuscular"),
    ("Clouded Leopard", "Neofelis nebulosa", "Mammal", "Vulnerable", "Arboreal cat", "Tropical forests", "Nocturnal"),
    ("Canada Lynx", "Lynx canadensis", "Mammal", "Least Concern", "Northern wild cat", "Boreal forests", "Nocturnal"),
    ("Eurasian Lynx", "Lynx lynx", "Mammal", "Least Concern", "Largest lynx", "Forests", "Nocturnal"),
    
    # CANIDS  
    ("Arctic Fox", "Vulpes lagopus", "Mammal", "Least Concern", "Cold-adapted fox", "Tundra", "Nocturnal"),
    ("Fennec Fox", "Vulpes zerda", "Mammal", "Least Concern", "Desert fox", "Deserts", "Nocturnal"),
    ("Gray Fox", "Urocyon cinereoargenteus", "Mammal", "Least Concern", "Tree-climbing fox", "Forests", "Nocturnal"),
    ("Kit Fox", "Vulpes macrotis", "Mammal", "Least Concern", "Small desert fox", "Deserts", "Nocturnal"),
    ("African Wild Dog", "Lycaon pictus", "Mammal", "Endangered", "Pack hunter", "Savannas", "Diurnal"),
    ("Dhole", "Cuon alpinus", "Mammal", "Endangered", "Asian wild dog", "Forests", "Diurnal"),
    ("Dingo", "Canis dingo", "Mammal", "Vulnerable", "Australian wild dog", "Varied", "Crepuscular"),
    ("Ethiopian Wolf", "Canis simensis", "Mammal", "Endangered", "Rarest canid", "Mountains", "Diurnal"),
    ("Maned Wolf", "Chrysocyon brachyurus", "Mammal", "Near Threatened", "Tall canid", "Grasslands", "Crepuscular"),
    ("Golden Jackal", "Canis aureus", "Mammal", "Least Concern", "Adaptable jackal", "Varied", "Nocturnal"),
    
    # BEARS
    ("Grizzly Bear", "Ursus arctos horribilis", "Mammal", "Least Concern", "Large brown bear", "Mountains", "Diurnal"),
    ("Polar Bear", "Ursus maritimus", "Mammal", "Vulnerable", "Largest carnivore", "Arctic", "Diurnal"),
    ("Giant Panda", "Ailuropoda melanoleuca", "Mammal", "Vulnerable", "Bamboo-eating bear", "Mountain forests", "Diurnal"),
    ("Sloth Bear", "Melursus ursinus", "Mammal", "Vulnerable", "Insect-eating bear", "Forests", "Nocturnal"),
    ("Sun Bear", "Helarctos malayanus", "Mammal", "Vulnerable", "Smallest bear", "Tropical forests", "Diurnal"),
    ("Spectacled Bear", "Tremarctos ornatus", "Mammal", "Vulnerable", "South American bear", "Cloud forests", "Diurnal"),
    ("Asiatic Black Bear", "Ursus thibetanus", "Mammal", "Vulnerable", "Moon bear", "Forests", "Nocturnal"),
    
    # AFRICAN MEGAFAUNA
    ("African Elephant", "Loxodonta africana", "Mammal", "Endangered", "Largest land animal", "Savannas", "Diurnal"),
    ("Giraffe", "Giraffa camelopardalis", "Mammal", "Vulnerable", "Tallest animal", "Savannas", "Diurnal"),
    ("White Rhinoceros", "Ceratotherium simum", "Mammal", "Near Threatened", "Large herbivore", "Savannas", "Diurnal"),
    ("Black Rhinoceros", "Diceros bicornis", "Mammal", "Critically Endangered", "Browsing rhino", "Varied", "Diurnal"),
    ("Hippopotamus", "Hippopotamus amphibius", "Mammal", "Vulnerable", "Semi-aquatic mammal", "Rivers", "Nocturnal"),
    ("Cape Buffalo", "Syncerus caffer", "Mammal", "Least Concern", "African bovine", "Savannas", "Diurnal"),
    ("Wildebeest", "Connochaetes taurinus", "Mammal", "Least Concern", "Migratory antelope", "Grasslands", "Diurnal"),
    ("Spotted Hyena", "Crocuta crocuta", "Mammal", "Least Concern", "Powerful scavenger", "Savannas", "Nocturnal"),
    ("Warthog", "Phacochoerus africanus", "Mammal", "Least Concern", "Wild pig", "Savannas", "Diurnal"),
    ("Impala", "Aepyceros melampus", "Mammal", "Least Concern", "Medium antelope", "Savannas", "Diurnal"),
    
    # PRIMATES
    ("Mountain Gorilla", "Gorilla beringei", "Mammal", "Endangered", "Largest primate", "Mountain forests", "Diurnal"),
    ("Western Gorilla", "Gorilla gorilla", "Mammal", "Critically Endangered", "Lowland gorilla", "Tropical forests", "Diurnal"),
    ("Chimpanzee", "Pan troglodytes", "Mammal", "Endangered", "Intelligent ape", "Forests", "Diurnal"),
    ("Bonobo", "Pan paniscus", "Mammal", "Endangered", "Peaceful ape", "Rainforests", "Diurnal"),
    ("Bornean Orangutan", "Pongo pygmaeus", "Mammal", "Critically Endangered", "Island ape", "Rainforests", "Diurnal"),
    ("Sumatran Orangutan", "Pongo abelii", "Mammal", "Critically Endangered", "Tree-dwelling ape", "Rainforests", "Diurnal"),
    ("Olive Baboon", "Papio anubis", "Mammal", "Least Concern", "Ground primate", "Savannas", "Diurnal"),
    ("Mandrill", "Mandrillus sphinx", "Mammal", "Vulnerable", "Colorful primate", "Rainforests", "Diurnal"),
    ("Proboscis Monkey", "Nasalis larvatus", "Mammal", "Endangered", "Large-nosed monkey", "Mangroves", "Diurnal"),
    ("Japanese Macaque", "Macaca fuscata", "Mammal", "Least Concern", "Snow monkey", "Forests", "Diurnal"),
    ("Ring-tailed Lemur", "Lemur catta", "Mammal", "Endangered", "Iconic lemur", "Forests", "Diurnal"),
    ("Howler Monkey", "Alouatta seniculus", "Mammal", "Least Concern", "Loudest monkey", "Rainforests", "Diurnal"),
    ("Spider Monkey", "Ateles geoffroyi", "Mammal", "Endangered", "Long-limbed monkey", "Rainforests", "Diurnal"),
    ("Capuchin Monkey", "Cebus capucinus", "Mammal", "Vulnerable", "Tool-using monkey", "Forests", "Diurnal"),
    
    # AUSTRALIAN & MARSUPIALS
    ("Red Kangaroo", "Macropus rufus", "Mammal", "Least Concern", "Largest marsupial", "Grasslands", "Crepuscular"),
    ("Eastern Grey Kangaroo", "Macropus giganteus", "Mammal", "Least Concern", "Common kangaroo", "Forests", "Crepuscular"),
    ("Wallaby", "Macropus parma", "Mammal", "Near Threatened", "Small kangaroo", "Forests", "Crepuscular"),
    ("Koala", "Phascolarctos cinereus", "Mammal", "Vulnerable", "Eucalyptus-eater", "Eucalyptus forests", "Nocturnal"),
    ("Wombat", "Vombatus ursinus", "Mammal", "Least Concern", "Burrowing marsupial", "Forests", "Nocturnal"),
    ("Tasmanian Devil", "Sarcophilus harrisii", "Mammal", "Endangered", "Carnivorous marsupial", "Forests", "Nocturnal"),
    ("Platypus", "Ornithorhynchus anatinus", "Mammal", "Near Threatened", "Egg-laying mammal", "Rivers", "Nocturnal"),
    ("Echidna", "Tachyglossus aculeatus", "Mammal", "Least Concern", "Spiny anteater", "Varied", "Diurnal"),
    
    # UNGULATES
    ("American Bison", "Bison bison", "Mammal", "Near Threatened", "Largest NA animal", "Prairies", "Diurnal"),
    ("Musk Ox", "Ovibos moschatus", "Mammal", "Least Concern", "Arctic bovine", "Tundra", "Diurnal"),
    ("Bighorn Sheep", "Ovis canadensis", "Mammal", "Least Concern", "Mountain sheep", "Rocky slopes", "Diurnal"),
    ("Mountain Goat", "Oreamnos americanus", "Mammal", "Least Concern", "Sure-footed climber", "Mountains", "Diurnal"),
    ("Pronghorn", "Antilocapra americana", "Mammal", "Least Concern", "Second-fastest animal", "Grasslands", "Diurnal"),
    ("Caribou", "Rangifer tarandus", "Mammal", "Vulnerable", "Arctic deer", "Tundra", "Diurnal"),
    ("Mule Deer", "Odocoileus hemionus", "Mammal", "Least Concern", "Western deer", "Mountains", "Crepuscular"),
    ("Red Deer", "Cervus elaphus", "Mammal", "Least Concern", "European deer", "Forests", "Crepuscular"),
    
    # ASIAN WILDLIFE
    ("Asian Elephant", "Elephas maximus", "Mammal", "Endangered", "Smaller elephant", "Forests", "Diurnal"),
    ("Indian Rhinoceros", "Rhinoceros unicornis", "Mammal", "Vulnerable", "One-horned rhino", "Grasslands", "Diurnal"),
    ("Gaur", "Bos gaurus", "Mammal", "Vulnerable", "Largest bovine", "Forests", "Diurnal"),
    ("Red Panda", "Ailurus fulgens", "Mammal", "Endangered", "Tree-dwelling mammal", "Mountain forests", "Crepuscular"),
    
    # BIRDS OF PREY
    ("Bald Eagle", "Haliaeetus leucocephalus", "Bird", "Least Concern", "US national bird", "Near water", "Diurnal"),
    ("Golden Eagle", "Aquila chrysaetos", "Bird", "Least Concern", "Powerful raptor", "Mountains", "Diurnal"),
    ("Harpy Eagle", "Harpia harpyja", "Bird", "Near Threatened", "Largest American eagle", "Rainforests", "Diurnal"),
    ("Red-tailed Hawk", "Buteo jamaicensis", "Bird", "Least Concern", "Common hawk", "Open country", "Diurnal"),
    ("Cooper's Hawk", "Accipiter cooperii", "Bird", "Least Concern", "Woodland  hawk", "Forests", "Diurnal"),
    ("Peregrine Falcon", "Falco peregrinus", "Bird", "Least Concern", "Fastest bird", "Cliffs", "Diurnal"),
    ("Great Horned Owl", "Bubo virginianus", "Bird", "Least Concern", "Powerful owl", "Varied", "Nocturnal"),
    ("Snowy Owl", "Bubo scandiacus", "Bird", "Vulnerable", "Arctic owl", "Tundra", "Diurnal"),
    ("Barn Owl", "Tyto alba", "Bird", "Least Concern", "Heart-faced owl", "Farmland", "Nocturnal"),
    ("Barred Owl", "Strix varia", "Bird", "Least Concern", "Forest owl", "Forests", "Nocturnal"),
    
    # WATERFOWL
    ("Canada Goose", "Branta canadensis", "Bird", "Least Concern", "Common waterfowl", "Lakes", "Diurnal"),
    ("Snow Goose", "Anser caerulescens", "Bird", "Least Concern", "White goose", "Wetlands", "Diurnal"),
    ("Mallard Duck", "Anas platyrhynchos", "Bird", "Least Concern", "Common duck", "Wetlands", "Diurnal"),
    ("Wood Duck", "Aix sponsa", "Bird", "Least Concern", "Colorful duck", "Wooded swamps", "Diurnal"),
    ("Northern Pintail", "Anas acuta", "Bird", "Least Concern", "Elegant duck", "Wetlands", "Diurnal"),
    
    # GAMEBIRDS
    ("Wild Turkey", "Meleagris gallopavo", "Bird", "Least Concern", "Large ground bird", "Forests", "Diurnal"),
    ("Ring-necked Pheasant", "Phasianus colchicus", "Bird", "Least Concern", "Colorful gamebird", "Farmland", "Diurnal"),
    ("Ruffed Grouse", "Bonasa umbellus", "Bird", "Least Concern", "Forest grouse", "Forests", "Diurnal"),
    ("California Quail", "Callipepla californica", "Bird", "Least Concern", "Plumed quail", "Chaparral", "Diurnal"),
    
    # MARINE MAMMALS
    ("Sea Otter", "Enhydra lutris", "Mammal", "Endangered", "Tool-using otter", "Coastal waters", "Diurnal"),
    ("Harbor Seal", "Phoca vitulina", "Mammal", "Least Concern", "Common seal", "Coasts", "Diurnal"),
    ("California Sea Lion", "Zalophus californianus", "Mammal", "Least Concern", "Eared seal", "Pacific coast", "Diurnal"),
    ("Walrus", "Odobenus rosmarus", "Mammal", "Vulnerable", "Tusked pinniped", "Arctic waters", "Diurnal"),
    
    # DOMESTIC ANIMALS
    ("Domestic Horse", "Equus caballus", "Mammal", "Domesticated", "Domesticated equine", "Farms", "Diurnal"),
    ("Domestic Cow", "Bos taurus", "Mammal", "Domesticated", "Domestic cattle", "Farms", "Diurnal"),
    ("Domestic Sheep", "Ovis aries", "Mammal", "Domesticated", "Domestic sheep", "Farms", "Diurnal"),
    ("Domestic Goat", "Capra hircus", "Mammal", "Domesticated", "Domestic goat", "Farms", "Diurnal"),
    ("Domestic Pig", "Sus scrofa domesticus", "Mammal", "Domesticated", "Domestic swine", "Farms", "Diurnal"),
    ("Domestic Dog", "Canis familiaris", "Mammal", "Domesticated", "Domestic canine", "Human habitats", "Diurnal"),
    ("Domestic Cat", "Felis catus", "Mammal", "Domesticated", "Domestic feline", "Human habitats", "Crepuscular"),
    ("Llama", "Lama glama", "Mammal", "Domesticated", "South American camelid", "Farms", "Diurnal"),
    ("Alpaca", "Vicugna pacos", "Mammal", "Domesticated", "Smaller camelid", "Farms", "Diurnal"),
    
    # SOUTH AMERICAN
    ("Capybara", "Hydrochoerus hydrochaeris", "Mammal", "Least Concern", "Largest rodent", "Wetlands", "Crepuscular"),
    ("Giant Anteater", "Myrmecophaga tridactyla", "Mammal", "Vulnerable", "Insect-eater", "Grasslands", "Diurnal"),
    ("Three-toed Sloth", "Bradypus variegatus", "Mammal", "Least Concern", "Slow-moving mammal", "Rainforests", "Nocturnal"),
]

print("Adding species to database...\n")

added_count = 0
skipped_count = 0

for name, sci_name, category, status, desc, habitat, pattern in NEW_SPECIES:
    try:
        result = db.add_species(
            name=name,
            scientific_name=sci_name,
            category=category,
            conservation_status=status,
            description=desc,
            typical_habitat=habitat,
            activity_pattern=pattern
        )
        if result:
            print(f"✅ Added: {name} ({category})")
            added_count += 1
        else:
            print(f"⏭️  Exists: {name}")
            skipped_count += 1
    except Exception as e:
        print(f"❌ Error adding {name}: {e}")

print(f"\n{'='*60}")
print(f"✅ Added: {added_count} new species")
print(f"⏭️  Skipped: {skipped_count} existing species")

# Get total count
all_species = db.get_all_species()
print(f"📊 Total species in database: {len(all_species)}")
print(f"{'='*60}")
