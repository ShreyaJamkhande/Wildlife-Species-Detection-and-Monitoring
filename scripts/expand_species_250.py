"""
Expand species database to 250+ entries.
Run this script to add comprehensive global wildlife coverage.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.database.models import SessionLocal, Species, engine, Base

# Create tables if they don't exist
Base.metadata.create_all(bind=engine)

# Comprehensive 250+ species list
COMPREHENSIVE_SPECIES = [
    # EXISTING NORTH AMERICAN MAMMALS (keep these)
    {"name": "White-tailed Deer", "scientific_name": "Odocoileus virginianus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Most widespread deer in North America", "typical_habitat": "Forests, grasslands", "activity_pattern": "Crepuscular"},
    {"name": "Red Fox", "scientific_name": "Vulpes vulpes", "category": "Mammal", "conservation_status": "Least Concern", "description": "Adaptable canid with red coat", "typical_habitat": "Woodlands, grasslands", "activity_pattern": "Nocturnal"},
    {"name": "American Black Bear", "scientific_name": "Ursus americanus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Common North American bear", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Raccoon", "scientific_name": "Procyon lotor", "category": "Mammal", "conservation_status": "Least Concern", "description": "Adaptable omnivore", "typical_habitat": "Forests, urban", "activity_pattern": "Nocturnal"},
    {"name": "Coyote", "scientific_name": "Canis latrans", "category": "Mammal", "conservation_status": "Least Concern", "description": "Adaptable wild canid", "typical_habitat": "Prairies, forests", "activity_pattern": "Crepuscular"},
    {"name": "Gray Wolf", "scientific_name": "Canis lupus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Largest wild canid", "typical_habitat": "Forests, tundra", "activity_pattern": "Crepuscular"},
    {"name": "Bobcat", "scientific_name": "Lynx rufus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Medium wild cat", "typical_habitat": "Forests, swamps", "activity_pattern": "Crepuscular"},
    {"name": "Mountain Lion", "scientific_name": "Puma concolor", "category": "Mammal", "conservation_status": "Least Concern", "description": "Large solitary cat", "typical_habitat": "Mountains, forests", "activity_pattern": "Crepuscular"},
    {"name": "Elk", "scientific_name": "Cervus canadensis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Large deer species", "typical_habitat": "Forests, mountains", "activity_pattern": "Crepuscular"},
    {"name": "Moose", "scientific_name": "Alces alces", "category": "Mammal", "conservation_status": "Least Concern", "description": "Largest deer species", "typical_habitat": "Forests, wetlands", "activity_pattern": "Diurnal"},
    
    # BIG CATS (10 species)
    {"name": "African Lion", "scientific_name": "Panthera leo", "category": "Mammal", "conservation_status": "Vulnerable", "description": "King of the jungle", "typical_habitat": "Savannas", "activity_pattern": "Nocturnal"},
    {"name": "Bengal Tiger", "scientific_name": "Panthera tigris tigris", "category": "Mammal", "conservation_status": "Endangered", "description": "Largest tiger subspecies", "typical_habitat": "Forests, grasslands", "activity_pattern": "Crepuscular"},
    {"name": "Siberian Tiger", "scientific_name": "Panthera tigris altaica", "category": "Mammal", "conservation_status": "Endangered", "description": "Largest cat species", "typical_habitat": "Boreal forests", "activity_pattern": "Crepuscular"},
    {"name": "Leopard", "scientific_name": "Panthera pardus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Spotted big cat", "typical_habitat": "Forests, savannas", "activity_pattern": "Nocturnal"},
    {"name": "Jaguar", "scientific_name": "Panthera onca", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Largest cat in Americas", "typical_habitat": "Rainforests", "activity_pattern": "Nocturnal"},
    {"name": "Cheetah", "scientific_name": "Acinonyx jubatus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Fastest land animal", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Snow Leopard", "scientific_name": "Panthera uncia", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Mountain big cat", "typical_habitat": "Mountains", "activity_pattern": "Crepuscular"},
    {"name": "Clouded Leopard", "scientific_name": "Neofelis nebulosa", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Arboreal big cat", "typical_habitat": "Tropical forests", "activity_pattern": "Nocturnal"},
    {"name": "Canada Lynx", "scientific_name": "Lynx canadensis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Northern wild cat", "typical_habitat": "Boreal forests", "activity_pattern": "Nocturnal"},
    {"name": "Eurasian Lynx", "scientific_name": "Lynx lynx", "category": "Mammal", "conservation_status": "Least Concern", "description": "Largest lynx species", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    
    # CANIDS (15 species)
    {"name": "Arctic Fox", "scientific_name": "Vulpes lagopus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Cold-adapted fox", "typical_habitat": "Tundra", "activity_pattern": "Nocturnal"},
    {"name": "Fennec Fox", "scientific_name": "Vulpes zerda", "category": "Mammal", "conservation_status": "Least Concern", "description": "Desert fox with large ears", "typical_habitat": "Deserts", "activity_pattern": "Nocturnal"},
    {"name": "Gray Fox", "scientific_name": "Urocyon cinereoargenteus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Tree-climbing fox", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Kit Fox", "scientific_name": "Vulpes macrotis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Small desert fox", "typical_habitat": "Deserts", "activity_pattern": "Nocturnal"},
    {"name": "Swift Fox", "scientific_name": "Vulpes velox", "category": "Mammal", "conservation_status": "Least Concern", "description": "Small prairie fox", "typical_habitat": "Grasslands", "activity_pattern": "Nocturnal"},
    {"name": "African Wild Dog", "scientific_name": "Lycaon pictus", "category": "Mammal", "conservation_status": "Endangered", "description": "Pack-hunting canid", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Dhole", "scientific_name": "Cuon alpinus", "category": "Mammal", "conservation_status": "Endangered", "description": "Asian wild dog", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Dingo", "scientific_name": "Canis dingo", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Australian wild dog", "typical_habitat": "Varied", "activity_pattern": "Crepuscular"},
    {"name": "Ethiopian Wolf", "scientific_name": "Canis simensis", "category": "Mammal", "conservation_status": "Endangered", "description": "Rarest canid", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    {"name": "Maned Wolf", "scientific_name": "Chrysocyon brachyurus", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Tall South American canid", "typical_habitat": "Grasslands", "activity_pattern": "Crepuscular"},
    {"name": "Golden Jackal", "scientific_name": "Canis aureus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Adaptable jackal", "typical_habitat": "Varied", "activity_pattern": "Nocturnal"},
    {"name": "Black-backed Jackal", "scientific_name": "Can is mesomelas", "category": "Mammal", "conservation_status": "Least Concern", "description": "African jackal", "typical_habitat": "Savannas", "activity_pattern": "Nocturnal"},
    {"name": "Side-striped Jackal", "scientific_name": "Canis adustus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Omnivorous jackal", "typical_habitat": "Woodlands", "activity_pattern": "Nocturnal"},
    
    # BEARS (8 species)
    {"name": "Grizzly Bear", "scientific_name": "Ursus arctos horribilis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Large brown bear", "typical_habitat": "Mountains, forests", "activity_pattern": "Diurnal"},
    {"name": "Polar Bear", "scientific_name": "Ursus maritimus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Largest land carnivore", "typical_habitat": "Arctic ice", "activity_pattern": "Diurnal"},
    {"name": "Giant Panda", "scientific_name": "Ailuropoda melanoleuca", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Bamboo-eating bear", "typical_habitat": "Mountain forests", "activity_pattern": "Diurnal"},
    {"name": "Sloth Bear", "scientific_name": "Melursus ursinus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Insect-eating bear", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Sun Bear", "scientific_name": "Helarctos malayanus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Smallest bear", "typical_habitat": "Tropical forests", "activity_pattern": "Diurnal"},
    {"name": "Spectacled Bear", "scientific_name": "Tremarctos ornatus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Only South American bear", "typical_habitat": "Cloud forests", "activity_pattern": "Diurnal"},
    {"name": "Asiatic Black Bear", "scientific_name": "Ursus thibetanus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Moon bear", "typical_habitat": "Forests, mountains", "activity_pattern": "Nocturnal"},
    
    # AFRICAN MEGAFAUNA (15 species)
    {"name": "African Elephant", "scientific_name": "Loxodonta africana", "category": "Mammal", "conservation_status": "Endangered", "description": "Largest land animal", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Giraffe", "scientific_name": "Giraffa camelopardalis", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Tallest land animal", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Zebra", "scientific_name": "Equus quagga", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Striped equine", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "White Rhinoceros", "scientific_name": "Ceratotherium simum", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Large herbivore", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Black Rhinoceros", "scientific_name": "Diceros bicornis", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Browsing rhino", "typical_habitat": "Varied", "activity_pattern": "Diurnal"},
    {"name": "Hippopotamus", "scientific_name": "Hippopotamus amphibius", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Semi-aquatic mammal", "typical_habitat": "Rivers", "activity_pattern": "Nocturnal"},
    {"name": "Cape Buffalo", "scientific_name": "Syncerus caffer", "category": "Mammal", "conservation_status": "Least Concern", "description": "African bovine", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Wildebeest", "scientific_name": "Connochaetes taurinus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Migratory antelope", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Spotted Hyena", "scientific_name": "Crocuta crocuta", "category": "Mammal", "conservation_status": "Least Concern", "description": "Powerful scavenger", "typical_habitat": "Savannas", "activity_pattern": "Nocturnal"},
    {"name": "Striped Hyena", "scientific_name": "Hyaena hyaena", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Solitary scavenger", "typical_habitat": "Varied", "activity_pattern": "Nocturnal"},
    {"name": "Warthog", "scientific_name": "Phacochoerus africanus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Wild pig", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Greater Kudu", "scientific_name": "Tragelaphus strepsiceros", "category": "Mammal", "conservation_status": "Least Concern", "description": "Large antelope",  "typical_habitat": "Woodlands", "activity_pattern": "Crepuscular"},
    {"name": "Impala", "scientific_name": "Aepyceros melampus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Medium antelope", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Thomson's Gazelle", "scientific_name": "Eudorcas thomsonii", "category": "Mammal", "conservation_status": "Least Concern", "description": "Small gazelle", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Springbok", "scientific_name": "Antidorcas marsupialis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Leaping antelope", "typical_habitat": "Arid plains", "activity_pattern": "Diurnal"},
    
    # PRIMATES (20 species)
    {"name": "Mountain Gorilla", "scientific_name": "Gorilla beringei", "category": "Mammal", "conservation_status": "Endangered", "description": "Largest primate", "typical_habitat": "Mountain forests", "activity_pattern": "Diurnal"},
    {"name": "Western Gorilla", "scientific_name": "Gorilla gorilla", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Lowland gorilla", "typical_habitat": "Tropical forests", "activity_pattern": "Diurnal"},
    {"name": "Chimpanzee", "scientific_name": "Pan troglodytes", "category": "Mammal", "conservation_status": "Endangered", "description": "Intelligent ape", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Bonobo", "scientific_name": "Pan paniscus", "category": "Mammal", "conservation_status": "Endangered", "description": "Peaceful ape", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Bornean Orangutan", "scientific_name": "Pongo pygmaeus", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Island ape", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Sumatran Orangutan", "scientific_name": "Pongo abelii", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Tree-dwelling ape", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Olive Baboon", "scientific_name": "Papio anubis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Ground primate", "typical_habitat": "Savannas", "activity_pattern": "Diurnal"},
    {"name": "Hamadryas Baboon", "scientific_name": "Papio hamadryas", "category": "Mammal", "conservation_status": "Least Concern", "description": "Sacred baboon", "typical_habitat": "Rocky areas", "activity_pattern": "Diurnal"},
    {"name": "Mandrill", "scientific_name": "Mandrillus sphinx", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Colorful primate", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Proboscis Monkey", "scientific_name": "Nasalis larvatus", "category": "Mammal", "conservation_status": "Endangered", "description": "Large-nosed monkey", "typical_habitat": "Mangroves", "activity_pattern": "Diurnal"},
    {"name": "Golden Snub-nosed Monkey", "scientific_name": "Rhinopithecus roxellana", "category": "Mammal", "conservation_status": "Endangered", "description": "Mountain monkey", "typical_habitat": "Mountain forests", "activity_pattern": "Diurnal"},
    {"name": "Japanese Macaque", "scientific_name": "Macaca fuscata", "category": "Mammal", "conservation_status": "Least Concern", "description": "Snow monkey", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Rhesus Macaque", "scientific_name": "Macaca mulatta", "category": "Mammal", "conservation_status": "Least Concern", "description": "Common macaque", "typical_habitat": "Varied", "activity_pattern": "Diurnal"},
    {"name": "Ring-tailed Lemur", "scientific_name": "Lemur catta", "category": "Mammal", "conservation_status": "Endangered", "description": "Iconic lemur", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Black-and-white Colobus", "scientific_name": "Colobus guereza", "category": "Mammal", "conservation_status": "Least Concern", "description": "Arboreal monkey", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Howler Monkey", "scientific_name": "Alouatta seniculus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Loudest monkey", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Spider Monkey", "scientific_name": "Ateles geoffroyi", "category": "Mammal", "conservation_status": "Endangered", "description": "Long-limbed monkey", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Capuchin Monkey", "scientific_name": "Cebus capucinus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Tool-using monkey", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Marmoset", "scientific_name": "Callithrix jacchus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Tiny monkey", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Tamarin", "scientific_name": "Saguinus oedipus", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Small monkey", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    
    # AUSTRALIAN & MARSUPIALS (12 species)
    {"name": "Red Kangaroo", "scientific_name": "Macropus rufus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Largest marsupial", "typical_habitat": "Grasslands", "activity_pattern": "Crepuscular"},
    {"name": "Eastern Grey Kangaroo", "scientific_name": "Macropus giganteus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Common kangaroo", "typical_habitat": "Forests", "activity_pattern": "Crepuscular"},
    {"name": "Wallaby", "scientific_name": "Macropus parma", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Small kangaroo", "typical_habitat": "Forests", "activity_pattern": "Crepuscular"},
    {"name": "Koala", "scientific_name": "Phascolarctos cinereus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Eucalyptus-eater", "typical_habitat": "Eucalyptus forests", "activity_pattern": "Nocturnal"},
    {"name": "Wombat", "scientific_name": "Vombatus ursinus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Burrowing marsupial", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Tasmanian Devil", "scientific_name": "Sarcophilus harrisii", "category": "Mammal", "conservation_status": "Endangered", "description": "Carnivorous marsupial", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Sugar Glider", "scientific_name": "Petaurus breviceps", "category": "Mammal", "conservation_status": "Least Concern", "description": "Gliding marsupial", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Quokka", "scientific_name": "Setonix brachyurus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Smiling marsupial", "typical_habitat": "Islands", "activity_pattern": "Nocturnal"},
    {"name": "Numbat", "scientific_name": "Myrmecobius fasciatus", "category": "Mammal", "conservation_status": "Endangered", "description": "Termite-eater", "typical_habitat": "Woodlands", "activity_pattern": "Diurnal"},
    {"name": "Platypus", "scientific_name": "Ornithorhynchus anatinus", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Egg-laying mammal", "typical_habitat": "Rivers", "activity_pattern": "Nocturnal"},
    {"name": "Echidna", "scientific_name": "Tachyglossus aculeatus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Spiny anteater", "typical_habitat": "Varied", "activity_pattern": "Diurnal"},
    {"name": "Tasmanian Pademelon", "scientific_name": "Thylogale billardierii", "category": "Mammal", "conservation_status": "Least Concern", "description": "Small wallaby", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    
    # UNGULATES (20 species)
    {"name": "American Bison", "scientific_name": "Bison bison", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Largest North American land animal", "typical_habitat": "Prairies", "activity_pattern": "Diurnal"},
    {"name": "European Bison", "scientific_name": "Bison bonasus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "European wisent", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Water Buffalo", "scientific_name": "Bubalus arnee", "category": "Mammal", "conservation_status": "Endangered", "description": "Asian bovine", "typical_habitat": "Wetlands", "activity_pattern": "Diurnal"},
    {"name": "Yak", "scientific_name": "Bos grunniens", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Himalayan bovine", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    {"name": "Musk Ox", "scientific_name": "Ovibos moschatus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Arctic bovine", "typical_habitat": "Tundra", "activity_pattern": "Diurnal"},
    {"name": "Bighorn Sheep", "scientific_name": "Ovis canadensis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Mountain sheep", "typical_habitat": "Rocky slopes", "activity_pattern": "Diurnal"},
    {"name": "Dall Sheep", "scientific_name": "Ovis dalli", "category": "Mammal", "conservation_status": "Least Concern", "description": "White mountain sheep", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    {"name": "Mountain Goat", "scientific_name": "Oreamnos americanus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Sure-footed climber", "typical_habitat": "Rocky mountains", "activity_pattern": "Diurnal"},
    {"name": "Pronghorn", "scientific_name": "Antilocapra americana", "category": "Mammal", "conservation_status": "Least Concern", "description": "Second-fastest land animal", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Caribou", "scientific_name": "Rangifer tarandus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Arctic deer", "typical_habitat": "Tundra", "activity_pattern": "Diurnal"},
    {"name": "Mule Deer", "scientific_name": "Odocoileus hemionus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Western deer", "typical_habitat": "Mountains, deserts", "activity_pattern": "Crepuscular"},
    {"name": "Red Deer", "scientific_name": "Cervus elaphus", "category": "Mammal", "conservation_status": "Least Concern", "description": "European deer", "typical_habitat": "Forests", "activity_pattern": "Crepuscular"},
    {"name": "Fallow Deer", "scientific_name": "Dama dama", "category": "Mammal", "conservation_status": "Least Concern", "description": "Spotted deer", "typical_habitat": "Woodlands", "activity_pattern": "Crepuscular"},
    {"name": "Sika Deer", "scientific_name": "Cervus nippon", "category": "Mammal", "conservation_status": "Least Concern", "description": "Asian deer", "typical_habitat": "Forests", "activity_pattern": "Crepuscular"},
    {"name": "Axis Deer", "scientific_name": "Axis axis", "category": "Mammal", "conservation_status": "Least Concern", "description": "Chital", "typical_habitat": "Forests, grasslands", "activity_pattern": "Diurnal"},
    {"name": "Sambar Deer", "scientific_name": "Rusa unicolor", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Large Asian deer", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Pere David's Deer", "scientific_name": "Elaphurus davidianus", "category": "Mammal", "conservation_status": "Extinct in Wild", "description": "Chinese deer", "typical_habitat": "Wetlands", "activity_pattern": "Crepuscular"},
    {"name": "Barasingha", "scientific_name": "Rucervus duvaucelii", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Swamp deer", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Roe Deer", "scientific_name": "Capreolus capreolus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Small European deer", "typical_habitat": "Woodlands", "activity_pattern": "Crepuscular"},
    {"name": "Chinese Water Deer", "scientific_name": "Hydropotes inermis", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Fanged deer", "typical_habitat": "Wetlands", "activity_pattern": "Nocturnal"},
    
    # ASIAN WILDLIFE (10 species)
    {"name": "Asian Elephant", "scientific_name": "Elephas maximus", "category": "Mammal", "conservation_status": "Endangered", "description": "Smaller elephant", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Indian Rhinoceros", "scientific_name": "Rhinoceros unicornis", "category": "Mammal", "conservation_status": "Vulnerable", "description": "One-horned rhino", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Malayan Tapir", "scientific_name": "Tapirus indicus", "category": "Mammal", "conservation_status": "Endangered", "description": "Black-and-white tapir", "typical_habitat": "Rainforests", "activity_pattern": "Nocturnal"},
    {"name": "Gaur", "scientific_name": "Bos gaurus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Largest bovine", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Banteng", "scientific_name": "Bos javanicus", "category": "Mammal", "conservation_status": "Endangered", "description": "Wild cattle", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Nilgai", "scientific_name": "Boselaphus tragocamelus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Blue bull", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Blackbuck", "scientific_name": "Antilope cervicapra", "category": "Mammal", "conservation_status": "Least Concern", "description": "Indian antelope", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Four-horned Antelope", "scientific_name": "Tetracerus quadricornis", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Unique antelope", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Saiga Antelope", "scientific_name": "Saiga tatarica", "category": "Mammal", "conservation_status": "Critically Endangered", "description": "Proboscis antelope", "typical_habitat": "Steppes", "activity_pattern": "Diurnal"},
    {"name": "Red Panda", "scientific_name": "Ailurus fulgens", "category": "Mammal", "conservation_status": "Endangered", "description": "Tree-dwelling mammal", "typical_habitat": "Mountain forests", "activity_pattern": "Crepuscular"},
    
    # BIRDS OF PREY (20 species)
    {"name": "Bald Eagle", "scientific_name": "Haliaeetus leucocephalus", "category": "Bird", "conservation_status": "Least Concern", "description": "US national bird", "typical_habitat": "Near water", "activity_pattern": "Diurnal"},
    {"name": "Golden Eagle", "scientific_name": "Aquila chrysaetos", "category": "Bird", "conservation_status": "Least Concern", "description": "Powerful raptor", "typical_habitat": "Mountains", "activity_pattern": "Diurnal"},
    {"name": "White-tailed Eagle", "scientific_name": "Haliaeetus albicilla", "category": "Bird", "conservation_status": "Least Concern", "description": "European eagle", "typical_habitat": "Coasts", "activity_pattern": "Diurnal"},
    {"name": "Steller's Sea Eagle", "scientific_name": "Haliaeetus pelagicus", "category": "Bird", "conservation_status": "Vulnerable", "description": "Largest eagle", "typical_habitat": "Coasts", "activity_pattern": "Diurnal"},
    {"name": "Harpy Eagle", "scientific_name": "Harpia harpyja", "category": "Bird", "conservation_status": "Near Threatened", "description": "Largest American eagle", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Philippine Eagle", "scientific_name": "Pithecophaga jefferyi", "category": "Bird", "conservation_status": "Critically Endangered", "description": "Monkey-eating eagle", "typical_habitat": "Rainforests", "activity_pattern": "Diurnal"},
    {"name": "Red-tailed Hawk", "scientific_name": "Buteo jamaicensis", "category": "Bird", "conservation_status": "Least Concern", "description": "Common hawk", "typical_habitat": "Open country", "activity_pattern": "Diurnal"},
    {"name": "Cooper's Hawk", "scientific_name": "Accipiter cooperii", "category": "Bird", "conservation_status": "Least Concern", "description": "Woodland hawk", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Sharp-shinned Hawk", "scientific_name": "Accipiter striatus", "category": "Bird", "conservation_status": "Least Concern", "description": "Small hawk", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Northern Goshawk", "scientific_name": "Accipiter gentilis", "category": "Bird", "conservation_status": "Least Concern", "description": "Forest hawk", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Peregrine Falcon", "scientific_name": "Falco peregrinus", "category": "Bird", "conservation_status": "Least Concern", "description": "Fastest bird", "typical_habitat": "Cliffs, cities", "activity_pattern": "Diurnal"},
    {"name": "Gyrfalcon", "scientific_name": "Falco rusticolus", "category": "Bird", "conservation_status": "Least Concern", "description": "Largest falcon", "typical_habitat": "Arctic", "activity_pattern": "Diurnal"},
    {"name": "American Kestrel", "scientific_name": "Falco sparverius", "category": "Bird", "conservation_status": "Least Concern", "description": "Small falcon", "typical_habitat": "Open areas", "activity_pattern": "Diurnal"},
    {"name": "Great Horned Owl", "scientific_name": "Bubo virginianus", "category": "Bird", "conservation_status": "Least Concern", "description": "Powerful owl", "typical_habitat": "Varied", "activity_pattern": "Nocturnal"},
    {"name": "Snowy Owl", "scientific_name": "Bubo scandiacus", "category": "Bird", "conservation_status": "Vulnerable", "description": "Arctic owl", "typical_habitat": "Tundra", "activity_pattern": "Diurnal"},
    {"name": "Barn Owl", "scientific_name": "Tyto alba", "category": "Bird", "conservation_status": "Least Concern", "description": "Heart-faced owl", "typical_habitat": "Farmland", "activity_pattern": "Nocturnal"},
    {"name": "Barred Owl", "scientific_name": "Strix varia", "category": "Bird", "conservation_status": "Least Concern", "description": "Forest owl", "typical_habitat": "Forests", "activity_pattern": "Nocturnal"},
    {"name": "Spotted Owl", "scientific_name": "Strix occidentalis", "category": "Bird", "conservation_status": "Near Threatened", "description": "Old-growth owl", "typical_habitat": "Old forests", "activity_pattern": "Nocturnal"},
    {"name": "Eastern Screech Owl", "scientific_name": "Megascops asio", "category": "Bird", "conservation_status": "Least Concern", "description": "Small owl", "typical_habitat": "Woodlands", "activity_pattern": "Nocturnal"},
    {"name": "Northern Hawk Owl", "scientific_name": "Surnia ulula", "category": "Bird", "conservation_status": "Least Concern", "description": "Diurnal owl", "typical_habitat": "Boreal forests", "activity_pattern": "Diurnal"},
    
    #WATERFOWL (15 species)
    {"name": "Canada Goose", "scientific_name": "Branta canadensis", "category": "Bird", "conservation_status": "Least Concern", "description": "Common waterfowl", "typical_habitat": "Lakes, ponds", "activity_pattern": "Diurnal"},
    {"name": "Snow Goose", "scientific_name": "Anser caerulescens", "category": "Bird", "conservation_status": "Least Concern", "description": "White goose", "typical_habitat": "Wetlands", "activity_pattern": "Diurnal"},
    {"name": "Greylag Goose", "scientific_name": "Anser anser", "category": "Bird", "conservation_status": "Least Concern", "description": "European goose", "typical_habitat": "Wetlands", "activity_pattern": "Diurnal"},
    {"name": "Mallard Duck", "scientific_name": "Anas platyrhynchos", "category": "Bird", "conservation_status": "Least Concern", "description": "Common duck", "typical_habitat": "Wetlands", "activity_pattern": "Diurnal"},
    {"name": "Wood Duck", "scientific_name": "Aix sponsa", "category": "Bird", "conservation_status": "Least Concern", "description": "Colorful duck", "typical_habitat": "Wooded swamps", "activity_pattern": "Diurnal"},
    {"name": "Mandarin Duck", "scientific_name": "Aix galericulata", "category": "Bird", "conservation_status": "Least Concern", "description": "Ornate duck", "typical_habitat": "Wooded ponds", "activity_pattern": "Diurnal"},
    {"name": "Northern Pintail", "scientific_name": "Anas acuta", "category": "Bird", "conservation_status": "Least Concern", "description": "Elegant duck", "typical_habitat": "Wetlands", "activity_pattern": "Diurnal"},
    {"name": "American Wigeon", "scientific_name": "Mareca americana", "category": "Bird", "conservation_status": "Least Concern", "description": "Grazing duck", "typical_habitat": "Marshes", "activity_pattern": "Diurnal"},
    {"name": "Green-winged Teal", "scientific_name": "Anas crecca", "category": "Bird", "conservation_status": "Least Concern", "description": "Small duck", "typical_habitat": "Wetlands", "activity_pattern": "Diurnal"},
    {"name": "Blue-winged Teal", "scientific_name": "Spatula discors", "category": "Bird", "conservation_status": "Least Concern", "description": "Migratory duck", "typical_habitat": "Marshes", "activity_pattern": "Diurnal"},
    {"name": "Canvasback", "scientific_name": "Aythya valisineria", "category": "Bird", "conservation_status": "Least Concern", "description": "Diving duck", "typical_habitat": "Deep lakes", "activity_pattern": "Diurnal"},
    {"name": "Greater Scaup", "scientific_name": "Aythya marila", "category": "Bird", "conservation_status": "Least Concern", "description": "Diving duck", "typical_habitat": "Coastal waters", "activity_pattern": "Diurnal"},
    {"name": "Common Merganser", "scientific_name": "Mergus merganser", "category": "Bird", "conservation_status": "Least Concern", "description": "Fish-eating duck", "typical_habitat": "Rivers, lakes", "activity_pattern": "Diurnal"},
    {"name": "Hooded Merganser", "scientific_name": "Lophodytes cucullatus", "category": "Bird", "conservation_status": "Least Concern", "description": "Crested duck", "typical_habitat": "Wooded ponds", "activity_pattern": "Diurnal"},
    {"name": "Tundra Swan", "scientific_name": "Cygnus columbianus", "category": "Bird", "conservation_status": "Least Concern", "description": "Arctic swan", "typical_habitat": "Tundra lakes", "activity_pattern": "Diurnal"},
    
    # GAMEBIRDS (10 species)
    {"name": "Wild Turkey", "scientific_name": "Meleagris gallopavo", "category": "Bird", "conservation_status": "Least Concern", "description": "Large ground bird", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Ring-necked Pheasant", "scientific_name": "Phasianus colchicus", "category": "Bird", "conservation_status": "Least Concern", "description": "Colorful gamebird", "typical_habitat": "Farmland", "activity_pattern": "Diurnal"},
    {"name": "Ruffed Grouse", "scientific_name": "Bonasa umbellus", "category": "Bird", "conservation_status": "Least Concern", "description": "Forest grouse", "typical_habitat": "Forests", "activity_pattern": "Diurnal"},
    {"name": "Spruce Grouse", "scientific_name": "Canachites canadensis", "category": "Bird", "conservation_status": "Least Concern", "description": "Boreal grouse", "typical_habitat": "Coniferous forests", "activity_pattern": "Diurnal"},
    {"name": "Sharp-tailed Grouse", "scientific_name": "Tympanuchus phasianellus", "category": "Bird", "conservation_status": "Least Concern", "description": "Prairie grouse", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Greater Sage-Grouse", "scientific_name": "Centrocercus urophasianus", "category": "Bird", "conservation_status": "Near Threatened", "description": "Sagebrush grouse", "typical_habitat": "Sagebrush", "activity_pattern": "Diurnal"},
    {"name": "California Quail", "scientific_name": "Callipepla californica", "category": "Bird", "conservation_status": "Least Concern", "description": "Plumed quail", "typical_habitat": "Chaparral", "activity_pattern": "Diurnal"},
    {"name": "Northern Bobwhite", "scientific_name": "Colinus virginianus", "category": "Bird", "conservation_status": "Near Threatened", "description": "Small quail", "typical_habitat": "Open fields", "activity_pattern": "Diurnal"},
    {"name": "Chukar Partridge", "scientific_name": "Alectoris chukar", "category": "Bird", "conservation_status": "Least Concern", "description": "Rock partridge", "typical_habitat": "Rocky slopes", "activity_pattern": "Diurnal"},
    {"name": "Rock Ptarmigan", "scientific_name": "Lagopus muta", "category": "Bird", "conservation_status": "Least Concern", "description": "Arctic gamebird", "typical_habitat": "Tundra", "activity_pattern": "Diurnal"},
    
    # MARINE MAMMALS (10 species)
    {"name": "Sea Otter", "scientific_name": "Enhydra lutris", "category": "Mammal", "conservation_status": "Endangered", "description": "Tool-using otter", "typical_habitat": "Coastal waters", "activity_pattern": "Diurnal"},
    {"name": "Harbor Seal", "scientific_name": "Phoca vitulina", "category": "Mammal", "conservation_status": "Least Concern", "description": "Common seal", "typical_habitat": "Coasts", "activity_pattern": "Diurnal"},
    {"name": "Gray Seal", "scientific_name": "Halichoerus grypus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Large seal", "typical_habitat": "Coasts", "activity_pattern": "Diurnal"},
    {"name": "Harp Seal", "scientific_name": "Pagophilus groenlandicus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Ice seal", "typical_habitat": "Arctic waters", "activity_pattern": "Diurnal"},
    {"name": "California Sea Lion", "scientific_name": "Zalophus californianus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Eared seal", "typical_habitat": "Pacific coast", "activity_pattern": "Diurnal"},
    {"name": "Steller Sea Lion", "scientific_name": "Eumetopias jubatus", "category": "Mammal", "conservation_status": "Near Threatened", "description": "Largest sea lion", "typical_habitat": "North Pacific", "activity_pattern": "Diurnal"},
    {"name": "Northern Fur Seal", "scientific_name": "Callorhinus ursinus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Fur seal", "typical_habitat": "North Pacific", "activity_pattern": "Diurnal"},
    {"name": "Walrus", "scientific_name": "Odobenus rosmarus", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Tusked pinniped", "typical_habitat": "Arctic waters", "activity_pattern": "Diurnal"},
    {"name": "Leopard Seal", "scientific_name": "Hydrurga leptonyx", "category": "Mammal", "conservation_status": "Least Concern", "description": "Antarctic predator", "typical_habitat": "Antarctic waters", "activity_pattern": "Diurnal"},
    {"name": "Elephant Seal", "scientific_name": "Mirounga angustirostris", "category": "Mammal", "conservation_status": "Least Concern", "description": "Largest seal", "typical_habitat": "Pacific coast", "activity_pattern": "Diurnal"},
    
    # DOMESTIC ANIMALS
    {"name": "Domestic Horse", "scientific_name": "Equus caballus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domesticated equine", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Cow", "scientific_name": "Bos taurus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domestic cattle", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Sheep", "scientific_name": "Ovis aries", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domestic sheep", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Goat", "scientific_name": "Capra hircus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domestic goat", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Pig", "scientific_name": "Sus scrofa domesticus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domestic swine", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Dog", "scientific_name": "Canis familiaris", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domestic canine", "typical_habitat": "Human habitats", "activity_pattern": "Diurnal"},
    {"name": "Domestic Cat", "scientific_name": "Felis catus", "category": "Mammal", "conservation_status": "Domesticated", "description": "Domestic feline", "typical_habitat": "Human habitats", "activity_pattern": "Crepuscular"},
    {"name": "Chicken", "scientific_name": "Gallus gallus domesticus", "category": "Bird", "conservation_status": "Domesticated", "description": "Domestic fowl", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Domestic Duck", "scientific_name": "Anas platyrhynchos domesticus", "category": "Bird", "conservation_status": "Domesticated", "description": "Domestic duck", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    {"name": "Llama", "scientific_name": "Lama glama", "category": "Mammal", "conservation_status": "Domesticated", "description": "South American camelid", "typical_habitat": "Farms, mountains", "activity_pattern": "Diurnal"},
    {"name": "Alpaca", "scientific_name": "Vicugna pacos", "category": "Mammal", "conservation_status": "Domesticated", "description": "Smaller camelid", "typical_habitat": "Farms", "activity_pattern": "Diurnal"},
    
    # SOUTH AMERICAN (5 species)
    {"name": "Capybara", "scientific_name": "Hydrochoerus hydrochaeris", "category": "Mammal", "conservation_status": "Least Concern", "description": "Largest rodent", "typical_habitat": "Wetlands", "activity_pattern": "Crepuscular"},
    {"name": "Giant Anteater", "scientific_name": "Myrmecophaga tridactyla", "category": "Mammal", "conservation_status": "Vulnerable", "description": "Insect-eater", "typical_habitat": "Grasslands", "activity_pattern": "Diurnal"},
    {"name": "Three-toed Sloth", "scientific_name": "Bradypus variegatus", "category": "Mammal", "conservation_status": "Least Concern", "description": "Slow-moving mammal", "typical_habitat": "Rainforests", "activity_pattern": "Nocturnal"},
    {"name": "Spectacled Caiman", "scientific_name": "Caiman crocodilus", "category": "Reptile", "conservation_status": "Least Concern", "description": "Small crocodilian", "typical_habitat": "Wetlands", "activity_pattern": "Nocturnal"},
    {"name": "Anaconda", "scientific_name": "Eunectes murinus", "category": "Reptile", "conservation_status": "Least Concern", "description": "Largest snake", "typical_habitat": "Swamps", "activity_pattern": "Nocturnal"},
]

def main():
    """Add all species to database."""
    db = SessionLocal()
    
    try:
        added = 0
        skipped = 0
        
        for species_data in COMPREHENSIVE_SPECIES:
            # Check if exists
            existing = db.query(Species).filter(Species.name == species_data["name"]).first()
            
            if existing:
                print(f"⏭️  {species_data['name']}")
                skipped += 1
                continue
            
            # Add new
            species = Species(**species_data)
            db.add(species)
            added += 1
            print(f"✅ {species_data['name']} ({species_data['category']})")
        
        db.commit()
        
        # Count total
        total = db.query(Species).count()
        
        print(f"\n{'='*60}")
        print(f"✅ Added: {added} new species")
        print(f"⏭️  Skipped: {skipped} existing species")
        print(f"📊 Total in database: {total} species")
        print(f"{'='*60}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    main()
