"""
Species Classifier — Stage 2 of Hybrid Wildlife Detection Pipeline (v5)

Uses ImageNet pretrained ResNet50 for instant species recognition.
Builds the ImageNet→Wildlife mapping DYNAMICALLY by matching
ImageNet class names to wildlife keywords at runtime.

This is robust: it works with any ImageNet weight version because
it matches by name, not by fragile hardcoded class indices.
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
import cv2
from typing import Tuple, Optional, Dict, List, Set
from pathlib import Path

from ..utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Our 54 species (must match data/datasets/data.yaml)
# ---------------------------------------------------------------------------

SPECIES_CLASSES: List[str] = [
    "tiger", "lion", "leopard", "cheetah", "jaguar", "snow_leopard", "cougar",
    "bear", "polar_bear", "panda", "grizzly_bear",
    "wolf", "fox", "coyote", "jackal", "african_wild_dog",
    "elephant", "rhinoceros", "hippopotamus", "giraffe", "zebra",
    "buffalo", "bison", "camel",
    "deer", "moose", "elk", "antelope",
    "monkey", "gorilla", "chimpanzee", "orangutan", "baboon",
    "wild_boar", "dog", "horse", "kangaroo", "koala", "sloth",
    "peacock", "eagle", "owl", "hawk", "falcon", "parrot",
    "flamingo", "penguin", "ostrich",
    "snake", "crocodile", "lizard", "turtle", "komodo_dragon",
    "dolphin",
    "non_animal",
]

UNKNOWN_LABEL = "UNKNOWN_ANIMAL"

# Backward compat
SPECIES_FEATURES: Dict = {}


# ---------------------------------------------------------------------------
# Keyword → Wildlife species mapping
# Maps keywords found in ImageNet class names to our species.
# Order matters: more specific keywords first, generic ones last.
# ---------------------------------------------------------------------------

KEYWORD_TO_SPECIES: List[Tuple[str, str]] = [
    # ── Big cats ──
    ("tiger cat", "leopard"),  # "tiger cat" in ImageNet = tabby, not tiger
    ("tiger", "tiger"),
    ("lion", "lion"),
    ("cheetah", "cheetah"),
    ("snow leopard", "snow_leopard"),
    ("leopard", "leopard"),
    ("jaguar", "jaguar"),
    ("cougar", "cougar"),
    ("puma", "cougar"),
    ("mountain lion", "cougar"),
    ("lynx", "cougar"),

    # ── Bears ──
    ("giant panda", "panda"),
    ("lesser panda", "panda"),
    ("ice bear", "polar_bear"),
    ("polar bear", "polar_bear"),
    ("brown bear", "grizzly_bear"),
    ("american black bear", "bear"),
    ("bear", "bear"),

    # ── Canines (specific before generic) ──
    ("african hunting dog", "african_wild_dog"),
    ("wild dog", "african_wild_dog"),
    ("timber wolf", "wolf"),
    ("white wolf", "wolf"),
    ("red wolf", "wolf"),
    ("grey wolf", "wolf"),
    ("arctic wolf", "wolf"),
    ("wolf", "wolf"),
    ("coyote", "coyote"),
    ("dingo", "jackal"),
    ("jackal", "jackal"),
    ("hyena", "jackal"),
    ("red fox", "fox"),
    ("kit fox", "fox"),
    ("arctic fox", "fox"),
    ("grey fox", "fox"),
    ("fox squirrel", "_skip"),   # Not a fox!
    ("fox", "fox"),

    # ── Large mammals ──
    ("indian elephant", "elephant"),
    ("african elephant", "elephant"),
    ("elephant", "elephant"),
    ("rhinoceros", "rhinoceros"),
    ("hippopotamus", "hippopotamus"),
    ("hippo", "hippopotamus"),
    ("zebra", "zebra"),
    ("water buffalo", "buffalo"),
    ("buffalo", "buffalo"),
    ("bison", "bison"),
    ("ox", "buffalo"),
    ("arabian camel", "camel"),
    ("camel", "camel"),

    # ── Deer & antelope ──
    ("hartebeest", "antelope"),
    ("impala", "antelope"),
    ("gazelle", "antelope"),
    ("ibex", "antelope"),
    ("bighorn", "antelope"),
    ("ram", "antelope"),
    ("deer", "deer"),
    ("hog", "wild_boar"),

    # ── Primates ──
    ("orangutan", "orangutan"),
    ("gorilla", "gorilla"),
    ("chimpanzee", "chimpanzee"),
    ("chimp", "chimpanzee"),
    ("baboon", "baboon"),
    ("spider monkey", "monkey"),
    ("howler monkey", "monkey"),
    ("squirrel monkey", "monkey"),
    ("proboscis monkey", "monkey"),
    ("capuchin", "monkey"),
    ("macaque", "monkey"),
    ("langur", "monkey"),
    ("colobus", "monkey"),
    ("marmoset", "monkey"),
    ("guenon", "monkey"),
    ("monkey", "monkey"),
    ("gibbon", "monkey"),
    ("siamang", "monkey"),
    ("titi", "monkey"),

    # ── Other mammals ──
    ("warthog", "wild_boar"),
    ("wild boar", "wild_boar"),
    ("boar", "wild_boar"),
    ("sorrel", "horse"),
    ("horse", "horse"),
    ("wallaby", "kangaroo"),
    ("kangaroo", "kangaroo"),
    ("koala", "koala"),
    ("three-toed sloth", "sloth"),
    ("sloth", "sloth"),

    # ── Birds ──
    ("peacock", "peacock"),
    ("bald eagle", "eagle"),
    ("eagle", "eagle"),
    ("vulture", "eagle"),
    ("kite", "hawk"),
    ("hawk", "hawk"),
    ("great grey owl", "owl"),
    ("owl", "owl"),
    ("falcon", "falcon"),
    ("peregrine", "falcon"),
    ("lorikeet", "parrot"),
    ("macaw", "parrot"),
    ("cockatoo", "parrot"),
    ("african grey", "parrot"),
    ("parrot", "parrot"),
    ("flamingo", "flamingo"),
    ("king penguin", "penguin"),
    ("penguin", "penguin"),
    ("ostrich", "ostrich"),

    # ── Reptiles ──
    ("komodo dragon", "komodo_dragon"),
    ("komodo", "komodo_dragon"),
    ("nile crocodile", "crocodile"),
    ("american alligator", "crocodile"),
    ("alligator", "crocodile"),
    ("crocodile", "crocodile"),
    ("iguana", "lizard"),
    ("chameleon", "lizard"),
    ("agama", "lizard"),
    ("frilled lizard", "lizard"),
    ("gila monster", "lizard"),
    ("whiptail", "lizard"),
    ("alligator lizard", "lizard"),
    ("green lizard", "lizard"),
    ("lizard", "lizard"),
    ("leatherback turtle", "turtle"),
    ("mud turtle", "turtle"),
    ("terrapin", "turtle"),
    ("box turtle", "turtle"),
    ("loggerhead", "turtle"),
    ("turtle", "turtle"),
    ("boa", "snake"),
    ("python", "snake"),
    ("cobra", "snake"),
    ("mamba", "snake"),
    ("viper", "snake"),
    ("rattlesnake", "snake"),
    ("diamondback", "snake"),
    ("sidewinder", "snake"),
    ("king snake", "snake"),
    ("garter snake", "snake"),
    ("hognose", "snake"),
    ("ringneck", "snake"),
    ("water snake", "snake"),
    ("vine snake", "snake"),
    ("night snake", "snake"),
    ("green snake", "snake"),
    ("thunder snake", "snake"),
    ("snake", "snake"),
    ("sea snake", "snake"),

    # ── Marine ──
    ("dolphin", "dolphin"),
    ("killer whale", "dolphin"),
]


def _build_imagenet_mapping(labels: List[str]) -> Dict[int, str]:
    """
    Dynamically build ImageNet index → wildlife species mapping.
    Uses word-boundary aware matching to avoid false positives
    like 'bowl' matching 'owl' or 'foxhound' matching 'fox'.
    """
    import re
    mapping: Dict[int, str] = {}

    for idx, label in enumerate(labels):
        label_lower = label.lower().replace("_", " ").replace("-", " ")

        for keyword, species in KEYWORD_TO_SPECIES:
            # Use word boundary matching: keyword must appear as a whole word
            # \b ensures we don't match 'owl' in 'bowl' or 'fox' in 'foxhound'
            pattern = r'\b' + re.escape(keyword) + r'\b'
            if re.search(pattern, label_lower):
                if species != "_skip":
                    mapping[idx] = species
                break

    return mapping


class SpeciesClassifier:
    """
    Classifies detected animals into 54 wildlife species using
    ImageNet pretrained ResNet50 with dynamic keyword-based mapping.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = 'cuda',
        confidence_threshold: float = 0.10
    ):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.confidence_threshold = confidence_threshold
        self.classes = SPECIES_CLASSES

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.custom_model = None
        self.imagenet_model = None
        self.imagenet_labels: List[str] = []
        self.imagenet_to_wildlife: Dict[int, str] = {}

        if model_path and Path(model_path).exists():
            self._load_custom_model(model_path)
        else:
            self._load_imagenet_model()

    def _load_imagenet_model(self):
        """Load pretrained ImageNet ResNet50 and build dynamic mapping."""
        try:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            self.imagenet_model = models.resnet50(weights=weights)
            self.imagenet_model.to(self.device)
            self.imagenet_model.eval()

            # Get official ImageNet labels
            self.imagenet_labels = weights.meta["categories"]

            # Build dynamic mapping from keywords
            self.imagenet_to_wildlife = _build_imagenet_mapping(self.imagenet_labels)

            # Log mapping stats
            mapped_species = set(self.imagenet_to_wildlife.values())
            logger.info(
                f"ImageNet model loaded: {len(self.imagenet_labels)} classes, "
                f"{len(self.imagenet_to_wildlife)} mapped to "
                f"{len(mapped_species)} wildlife species"
            )

            # Log some key mappings for verification
            for idx, species in sorted(self.imagenet_to_wildlife.items()):
                if species in ("tiger", "lion", "deer", "wolf", "panda", "elephant"):
                    label = self.imagenet_labels[idx]
                    logger.info(f"  Verified: {idx}:{label} → {species}")

        except Exception as e:
            logger.error(f"Failed to load ImageNet model: {e}")
            self.imagenet_model = None

    def _load_custom_model(self, model_path: str):
        """Load custom-trained EfficientNet-B4."""
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            num_classes = checkpoint.get("num_classes", len(SPECIES_CLASSES))
            classes = checkpoint.get("classes", SPECIES_CLASSES)
            backbone = checkpoint.get("backbone", "efficientnet_b4")

            if backbone.startswith("efficientnet"):
                self.custom_model = models.efficientnet_b4(weights=None)
                in_features = self.custom_model.classifier[1].in_features
                self.custom_model.classifier = nn.Sequential(
                    nn.Dropout(p=0.4),
                    nn.Linear(in_features, 512),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=0.2),
                    nn.Linear(512, num_classes),
                )
            else:
                self.custom_model = models.resnet50(weights=None)
                in_features = self.custom_model.fc.in_features
                self.custom_model.fc = nn.Sequential(
                    nn.Dropout(p=0.3),
                    nn.Linear(in_features, 512),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=0.2),
                    nn.Linear(512, num_classes),
                )

            self.custom_model.load_state_dict(checkpoint["model_state_dict"])
            self.custom_model.to(self.device)
            self.custom_model.eval()
            self.classes = classes
            logger.info(f"Custom model loaded: {num_classes} classes")
        except Exception as e:
            logger.error(f"Custom model failed: {e}")
            self.custom_model = None
            self._load_imagenet_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify_species(
        self,
        image_crop: np.ndarray,
        generic_class: str = "",
        confidence: float = 0.5
    ) -> Tuple[str, float, str]:
        """
        Classify an animal crop into a specific wildlife species.

        Returns:
            (species_name, confidence, description)
        """
        if self.custom_model is not None:
            return self._classify_custom(image_crop)

        if self.imagenet_model is not None:
            return self._classify_imagenet(image_crop, generic_class, confidence)

        return generic_class, confidence, "No classifier"

    # ------------------------------------------------------------------
    # Custom model path
    # ------------------------------------------------------------------

    def _classify_custom(self, crop: np.ndarray) -> Tuple[str, float, str]:
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            tensor = self.transform(rgb).unsqueeze(0).to(self.device)

            with torch.no_grad():
                out = self.custom_model(tensor)
                probs = torch.softmax(out, dim=1)
                conf, idx = torch.max(probs, 1)

            conf_val = conf.item()
            idx_val = idx.item()

            if conf_val < self.confidence_threshold:
                return UNKNOWN_LABEL, conf_val, "Low confidence"

            species = self.classes[idx_val] if idx_val < len(self.classes) else UNKNOWN_LABEL
            return species, conf_val, "Custom model"
        except Exception as e:
            logger.error(f"Custom classify error: {e}")
            return UNKNOWN_LABEL, 0.0, "Error"

    # ------------------------------------------------------------------
    # ImageNet classification path
    # ------------------------------------------------------------------

    def _classify_imagenet(
        self,
        crop: np.ndarray,
        coco_class: str,
        yolo_conf: float
    ) -> Tuple[str, float, str]:
        """Classify using ImageNet pretrained model with dynamic name mapping."""
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            tensor = self.transform(rgb).unsqueeze(0).to(self.device)

            with torch.no_grad():
                out = self.imagenet_model(tensor)
                probs = torch.softmax(out, dim=1)

            # Get top-10 predictions (wider search for wildlife matches)
            topk_probs, topk_indices = torch.topk(probs, 10, dim=1)
            topk_probs = topk_probs[0].cpu().numpy()
            topk_indices = topk_indices[0].cpu().numpy()

            # Find best wildlife match in top-10
            best_species = None
            best_conf = 0.0
            best_label = ""

            for prob, idx in zip(topk_probs, topk_indices):
                idx = int(idx)
                label = self.imagenet_labels[idx] if idx < len(self.imagenet_labels) else "?"

                wildlife = self.imagenet_to_wildlife.get(idx)
                if wildlife is not None and float(prob) > best_conf:
                    best_conf = float(prob)
                    best_species = wildlife
                    best_label = label

            if best_species and best_conf > self.confidence_threshold:
                # Fuse with YOLO confidence
                fused = 0.6 * best_conf + 0.4 * yolo_conf
                desc = f"{best_label}"

                logger.debug(
                    f"ImageNet reclassify: YOLO={coco_class} → "
                    f"{best_species} ({best_label}, "
                    f"imgnet={best_conf:.2f}, fused={fused:.2f})"
                )
                return best_species, fused, desc

            # No wildlife match found — return best guess
            top_label = self.imagenet_labels[int(topk_indices[0])]
            top_prob = float(topk_probs[0])

            # Try to map via COCO class
            if coco_class.lower() in set(SPECIES_CLASSES):
                return coco_class.lower(), yolo_conf * 0.7, f"COCO: {coco_class}"

            return top_label, top_prob * 0.5, f"ImageNet: {top_label}"

        except Exception as e:
            logger.error(f"ImageNet classify error: {e}")
            return coco_class, yolo_conf, f"Error"


def create_species_classifier(
    model_path: Optional[str] = None,
) -> SpeciesClassifier:
    """Create species classifier for the hybrid pipeline."""
    return SpeciesClassifier(
        model_path=model_path,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        confidence_threshold=0.10
    )


if __name__ == '__main__':
    logger.info("Testing SpeciesClassifier (v5 — dynamic ImageNet mapping)")
    classifier = create_species_classifier()

    print(f"Species: {len(SPECIES_CLASSES)}")
    print(f"ImageNet mappings: {len(classifier.imagenet_to_wildlife)}")
    print(f"\nSample mappings:")
    for idx, sp in sorted(classifier.imagenet_to_wildlife.items())[:20]:
        label = classifier.imagenet_labels[idx]
        print(f"  {idx}: {label} → {sp}")

    test_img = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
    species, conf, reason = classifier.classify_species(test_img, 'dog', 0.85)
    print(f"\nTest: {species} ({conf:.2f}) — {reason}")
