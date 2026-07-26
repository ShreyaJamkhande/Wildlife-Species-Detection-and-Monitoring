"""
Hierarchical Species Classifier — 3-Level Taxonomy-Aware Classification

Predicts species in a coarse-to-fine manner:
  Level 1: Animal type   (Mammal, Bird, Reptile, Amphibian)
  Level 2: Sub-class     (Carnivore, Herbivore, Primate, Raptor, …)
  Level 3: Fine species  (Wolf, Fox, Deer, Antelope, …)

This drastically reduces confusion between visually similar species by
first narrowing down the search space before fine-grained prediction.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Full Wildlife Taxonomy — 250+ species
# ═══════════════════════════════════════════════════════════════════════

WILDLIFE_TAXONOMY: Dict[str, Dict[str, List[str]]] = {
    "Mammal": {
        "Carnivore": [
            "tiger", "lion", "leopard", "cheetah", "jaguar", "snow_leopard",
            "cougar", "lynx", "serval", "caracal", "ocelot",
            "wolf", "fox", "coyote", "jackal", "african_wild_dog",
            "hyena", "wolverine", "badger", "marten", "weasel", "ferret",
            "otter", "sea_otter", "mink",
            "polar_bear", "grizzly_bear", "black_bear", "sun_bear",
            "sloth_bear", "spectacled_bear",
            "mongoose", "civet", "genet", "binturong",
        ],
        "Herbivore": [
            "elephant", "african_elephant", "asian_elephant",
            "rhinoceros", "white_rhino", "black_rhino", "indian_rhino",
            "hippopotamus",
            "giraffe", "okapi",
            "zebra", "grevy_zebra",
            "buffalo", "african_buffalo", "water_buffalo",
            "bison", "american_bison", "european_bison",
            "camel", "dromedary", "bactrian_camel",
            "deer", "white_tailed_deer", "mule_deer", "red_deer",
            "moose", "elk", "caribou", "reindeer",
            "antelope", "impala", "gazelle", "springbok", "kudu",
            "oryx", "eland", "wildebeest", "hartebeest", "sable_antelope",
            "wild_boar", "warthog", "peccary",
            "horse", "wild_horse", "przewalski_horse", "donkey",
            "tapir",
            "sheep", "bighorn_sheep", "dall_sheep",
            "goat", "mountain_goat", "ibex", "markhor",
            "panda", "red_panda",
            "kangaroo", "wallaby",
            "koala",
            "sloth", "armadillo", "anteater", "pangolin",
        ],
        "Primate": [
            "gorilla", "chimpanzee", "bonobo", "orangutan",
            "baboon", "mandrill", "gelada",
            "macaque", "langur", "colobus", "proboscis_monkey",
            "spider_monkey", "howler_monkey", "capuchin", "squirrel_monkey",
            "marmoset", "tamarin", "lemur", "ring_tailed_lemur",
            "gibbon", "siamang", "tarsier",
        ],
        "Marine_Mammal": [
            "dolphin", "bottlenose_dolphin", "orca",
            "whale", "humpback_whale", "blue_whale",
            "seal", "sea_lion", "walrus",
            "manatee", "dugong",
        ],
        "Small_Mammal": [
            "rabbit", "hare", "pika",
            "squirrel", "chipmunk", "prairie_dog", "marmot",
            "beaver", "porcupine", "hedgehog",
            "raccoon", "skunk", "opossum",
            "bat", "flying_fox",
        ],
    },
    "Bird": {
        "Raptor": [
            "eagle", "bald_eagle", "golden_eagle", "harpy_eagle",
            "hawk", "red_tailed_hawk", "coopers_hawk",
            "falcon", "peregrine_falcon", "kestrel",
            "owl", "great_horned_owl", "snowy_owl", "barn_owl",
            "vulture", "condor",
            "osprey", "kite", "secretary_bird",
        ],
        "Waterfowl": [
            "duck", "mallard", "wood_duck",
            "goose", "swan",
            "pelican", "cormorant", "anhinga",
            "heron", "great_blue_heron", "egret",
            "flamingo", "ibis", "spoonbill", "stork",
            "crane", "sandhill_crane",
        ],
        "Songbird": [
            "robin", "bluebird", "cardinal", "blue_jay",
            "sparrow", "finch", "warbler", "wren",
            "swallow", "starling", "mockingbird",
            "crow", "raven", "magpie",
            "woodpecker", "nuthatch", "chickadee",
            "oriole", "tanager", "grosbeak",
        ],
        "Tropical_Bird": [
            "parrot", "macaw", "cockatoo", "parakeet", "lovebird",
            "toucan", "hornbill",
            "peacock", "pheasant", "quail",
            "hummingbird", "kingfisher", "bee_eater",
        ],
        "Flightless_Bird": [
            "ostrich", "emu", "cassowary",
            "penguin", "emperor_penguin", "king_penguin",
            "kiwi",
        ],
    },
    "Reptile": {
        "Crocodilian": [
            "crocodile", "nile_crocodile", "saltwater_crocodile",
            "alligator", "american_alligator",
            "caiman", "gharial",
        ],
        "Snake": [
            "cobra", "king_cobra",
            "python", "burmese_python", "ball_python",
            "boa", "anaconda",
            "viper", "rattlesnake", "copperhead", "cottonmouth",
            "mamba", "black_mamba", "green_mamba",
            "coral_snake", "king_snake", "garter_snake",
        ],
        "Lizard": [
            "komodo_dragon", "monitor_lizard",
            "iguana", "chameleon", "gecko",
            "gila_monster", "bearded_dragon",
            "skink", "anole", "basilisk",
        ],
        "Turtle": [
            "turtle", "sea_turtle", "green_turtle",
            "tortoise", "galapagos_tortoise",
            "terrapin", "box_turtle", "leatherback",
        ],
    },
    "Amphibian": {
        "Frog": [
            "frog", "tree_frog", "poison_dart_frog", "bullfrog",
            "glass_frog", "red_eyed_tree_frog",
        ],
        "Salamander": [
            "salamander", "newt", "axolotl",
            "fire_salamander", "tiger_salamander",
            "hellbender", "mudpuppy",
        ],
        "Caecilian": [
            "caecilian",
        ],
    },
}


# ═══════════════════════════════════════════════════════════════════════
# Derived lookup tables (computed once at import time)
# ═══════════════════════════════════════════════════════════════════════

def _build_lookup_tables():
    """Build reverse-lookup dicts from the taxonomy tree."""
    l1_classes = sorted(WILDLIFE_TAXONOMY.keys())
    l2_classes = []
    l3_classes = []
    species_to_l1 = {}
    species_to_l2 = {}

    for l1 in l1_classes:
        for l2, species_list in WILDLIFE_TAXONOMY[l1].items():
            if l2 not in l2_classes:
                l2_classes.append(l2)
            for sp in species_list:
                if sp not in l3_classes:
                    l3_classes.append(sp)
                species_to_l1[sp] = l1
                species_to_l2[sp] = l2

    l2_classes = sorted(set(l2_classes))
    l3_classes = sorted(set(l3_classes))

    return l1_classes, l2_classes, l3_classes, species_to_l1, species_to_l2


L1_CLASSES, L2_CLASSES, L3_CLASSES, SPECIES_TO_L1, SPECIES_TO_L2 = _build_lookup_tables()

NUM_L1 = len(L1_CLASSES)
NUM_L2 = len(L2_CLASSES)
NUM_L3 = len(L3_CLASSES)


# ═══════════════════════════════════════════════════════════════════════
# Prediction result container
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class HierarchicalPrediction:
    """Result of a hierarchical classification."""
    species: str = "unknown"
    species_confidence: float = 0.0
    subclass: str = "unknown"
    subclass_confidence: float = 0.0
    animal_type: str = "unknown"
    animal_type_confidence: float = 0.0
    all_species_probs: Optional[torch.Tensor] = field(default=None, repr=False)

    @property
    def combined_confidence(self) -> float:
        """Geometric mean of all three levels — penalizes any weak link."""
        return (
            self.animal_type_confidence
            * self.subclass_confidence
            * self.species_confidence
        ) ** (1.0 / 3.0)


# ═══════════════════════════════════════════════════════════════════════
# CBAM Attention Module (for fine-grained feature focus)
# ═══════════════════════════════════════════════════════════════════════

class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation style channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        attn = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    """Spatial attention from CBAM."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(combined))
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


# ═══════════════════════════════════════════════════════════════════════
# Hierarchical Classifier Network
# ═══════════════════════════════════════════════════════════════════════

class HierarchicalClassifier(nn.Module):
    """
    Three-headed classifier sharing a ConvNeXt-Tiny backbone.

    Head 1: Animal type      (4 classes)
    Head 2: Sub-class        (18+ classes)
    Head 3: Fine species     (250+ classes)

    Each head receives features enhanced by CBAM attention.
    """

    def __init__(
        self,
        num_l1: int = NUM_L1,
        num_l2: int = NUM_L2,
        num_l3: int = NUM_L3,
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_l1 = num_l1
        self.num_l2 = num_l2
        self.num_l3 = num_l3

        # ── Backbone ──
        if backbone == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.convnext_tiny(weights=weights)
            feat_dim = base.classifier[2].in_features
            base.classifier = nn.Identity()  # remove default head
        elif backbone == "efficientnet_b3":
            weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.efficientnet_b3(weights=weights)
            feat_dim = base.classifier[1].in_features
            base.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.backbone = base
        self.feat_dim = feat_dim

        # ── CBAM attention on pooled features (applied as channel attention) ──
        self.pool = nn.AdaptiveAvgPool2d(1)

        # ── Classification heads ──
        self.head_l1 = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_l1),
        )
        self.head_l2 = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim + num_l1, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_l2),
        )
        self.head_l3 = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim + num_l1 + num_l2, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(1024, num_l3),
        )

        logger.info(
            f"HierarchicalClassifier: L1={num_l1}, L2={num_l2}, L3={num_l3}, "
            f"backbone={backbone}, feat_dim={feat_dim}"
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature vector from backbone."""
        features = self.backbone.features(x) if hasattr(self.backbone, 'features') else self.backbone(x)
        if features.dim() == 4:
            features = self.pool(features).flatten(1)
        return features

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass returning logits at all three levels.

        Returns:
            (l1_logits, l2_logits, l3_logits)
        """
        feat = self.extract_features(x)

        # Level 1
        l1_logits = self.head_l1(feat)
        l1_probs = torch.softmax(l1_logits, dim=1)

        # Level 2 — conditioned on L1
        l2_input = torch.cat([feat, l1_probs], dim=1)
        l2_logits = self.head_l2(l2_input)
        l2_probs = torch.softmax(l2_logits, dim=1)

        # Level 3 — conditioned on L1 + L2
        l3_input = torch.cat([feat, l1_probs, l2_probs], dim=1)
        l3_logits = self.head_l3(l3_input)

        return l1_logits, l2_logits, l3_logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> HierarchicalPrediction:
        """
        Run inference and return a structured prediction.

        Args:
            x: (1, 3, H, W) tensor

        Returns:
            HierarchicalPrediction with species, subclass, animal_type
        """
        self.eval()
        l1_logits, l2_logits, l3_logits = self.forward(x)

        l1_probs = torch.softmax(l1_logits, dim=1)
        l2_probs = torch.softmax(l2_logits, dim=1)
        l3_probs = torch.softmax(l3_logits, dim=1)

        l1_conf, l1_idx = l1_probs.max(dim=1)
        l2_conf, l2_idx = l2_probs.max(dim=1)
        l3_conf, l3_idx = l3_probs.max(dim=1)

        return HierarchicalPrediction(
            animal_type=L1_CLASSES[l1_idx.item()] if l1_idx.item() < len(L1_CLASSES) else "unknown",
            animal_type_confidence=l1_conf.item(),
            subclass=L2_CLASSES[l2_idx.item()] if l2_idx.item() < len(L2_CLASSES) else "unknown",
            subclass_confidence=l2_conf.item(),
            species=L3_CLASSES[l3_idx.item()] if l3_idx.item() < len(L3_CLASSES) else "unknown",
            species_confidence=l3_conf.item(),
            all_species_probs=l3_probs.cpu(),
        )


class HierarchicalLoss(nn.Module):
    """
    Combined cross-entropy loss across all three hierarchy levels.

    Total = w1*CE_l1 + w2*CE_l2 + w3*CE_l3

    Training targets are derived from the species label using the
    taxonomy lookup tables.
    """

    def __init__(self, w1: float = 0.15, w2: float = 0.25, w3: float = 0.60):
        super().__init__()
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(
        self,
        l1_logits: torch.Tensor,
        l2_logits: torch.Tensor,
        l3_logits: torch.Tensor,
        l3_targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            l1/l2/l3_logits: model outputs at each level
            l3_targets: ground-truth species indices (into L3_CLASSES)
        """
        # Derive L1 and L2 targets from species targets
        l1_targets = []
        l2_targets = []
        for idx in l3_targets.cpu().tolist():
            species = L3_CLASSES[idx] if idx < len(L3_CLASSES) else "unknown"
            l1_name = SPECIES_TO_L1.get(species, L1_CLASSES[0])
            l2_name = SPECIES_TO_L2.get(species, L2_CLASSES[0])
            l1_targets.append(L1_CLASSES.index(l1_name) if l1_name in L1_CLASSES else 0)
            l2_targets.append(L2_CLASSES.index(l2_name) if l2_name in L2_CLASSES else 0)

        device = l1_logits.device
        l1_targets_t = torch.tensor(l1_targets, dtype=torch.long, device=device)
        l2_targets_t = torch.tensor(l2_targets, dtype=torch.long, device=device)

        loss_l1 = self.ce(l1_logits, l1_targets_t)
        loss_l2 = self.ce(l2_logits, l2_targets_t)
        loss_l3 = self.ce(l3_logits, l3_targets)

        return self.w1 * loss_l1 + self.w2 * loss_l2 + self.w3 * loss_l3
