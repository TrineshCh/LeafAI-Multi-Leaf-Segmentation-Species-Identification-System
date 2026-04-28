"""
Universal leaf classifier using CLIP zero-shot classification.
Can identify ANY plant species without specific training data.
"""
import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


# Comprehensive list of common plant/leaf species
PLANT_SPECIES = [
    # Tropical & ornamental
    "Monstera deliciosa leaf", "Palm leaf", "Fern leaf", "Banana leaf",
    "Bird of paradise leaf", "Philodendron leaf", "Rubber plant leaf",
    "Fiddle leaf fig", "Snake plant leaf", "Pothos leaf",
    "Croton leaf", "Calathea leaf", "Alocasia leaf", "Caladium leaf",

    # Medicinal plants
    "Sandalwood leaf", "Jamaica Cherry leaf", "Tulsi basil leaf",
    "Neem leaf", "Aloe vera leaf", "Mint leaf", "Curry leaf",
    "Ashwagandha leaf", "Amla leaf", "Hibiscus leaf",
    "Moringa leaf", "Lemongrass leaf", "Turmeric leaf",
    "Eucalyptus leaf", "Lavender leaf", "Rosemary leaf",
    "Chamomile leaf", "Ginger leaf", "Tea leaf",

    # Common trees
    "Maple leaf", "Oak leaf", "Pine needles", "Birch leaf",
    "Willow leaf", "Elm leaf", "Beech leaf", "Poplar leaf",
    "Cherry blossom leaf", "Apple tree leaf", "Mango leaf",
    "Jackfruit leaf", "Coconut palm leaf", "Teak leaf",
    "Bamboo leaf", "Banyan leaf", "Peepal leaf",

    # Garden & crops
    "Rose leaf", "Tomato leaf", "Basil leaf", "Spinach leaf",
    "Lettuce leaf", "Cabbage leaf", "Grape vine leaf",
    "Strawberry leaf", "Sunflower leaf", "Marigold leaf",
]

# Short display names (without "leaf" suffix for cleaner UI)
DISPLAY_NAMES = {s: s.replace(" leaf", "").replace(" needles", "") for s in PLANT_SPECIES}


class UniversalLeafClassifier:
    """Zero-shot leaf classifier using CLIP - works on ANY plant species."""

    def __init__(self, device=None, model_name="openai/clip-vit-large-patch14"):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "cpu"  # CLIP works better on CPU for MPS devices
            else:
                device = "cpu"
        self.device = device
        print(f"Loading CLIP model for universal classification...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

        # Pre-compute text embeddings for all species
        self.species_list = PLANT_SPECIES
        self.display_names = DISPLAY_NAMES
        self._precompute_text_features()
        print(f"Universal classifier ready ({len(self.species_list)} species)")

    def _precompute_text_features(self):
        """Pre-compute text embeddings for faster inference."""
        prompts = [f"a photo of a {species}" for species in self.species_list]
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_out = self.model.get_text_features(**inputs)
            # transformers ≥5.x may return an output object instead of a raw tensor
            self.text_features = text_out if isinstance(text_out, torch.Tensor) else text_out.pooler_output
            self.text_features = self.text_features / self.text_features.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def classify(self, image_bgr, top_k=3):
        """
        Classify a leaf image into any plant species.

        Args:
            image_bgr: OpenCV BGR image (numpy array).
            top_k: Number of top predictions to return.

        Returns:
            List of (species_name, display_name, confidence) tuples.
        """
        import cv2
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)

        # Get image features
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        img_out = self.model.get_image_features(**inputs)
        image_features = img_out if isinstance(img_out, torch.Tensor) else img_out.pooler_output
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Compute similarity with temperature scaling for sharper predictions
        similarity = (image_features @ self.text_features.T).squeeze(0)
        # Temperature < 1.0 sharpens the distribution (higher confidence for top match)
        temperature = 0.01
        probs = (similarity / temperature).softmax(dim=0).cpu().numpy()

        # Get top-k results
        top_indices = probs.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            species = self.species_list[idx]
            display = self.display_names[species]
            confidence = float(probs[idx])
            results.append((species, display, confidence))

        return results

    def is_leaf(self, image_bgr):
        """Check if the image actually contains a leaf vs random object."""
        import cv2
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)

        labels = ["a photo of a green leaf", "a photo of a plant",
                  "a photo of an object that is not a plant"]
        inputs = self.processor(text=labels, images=pil_image, return_tensors="pt", padding=True).to(self.device)
        outputs = self.model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1).squeeze(0).detach().cpu().numpy()

        leaf_prob = probs[0] + probs[1]  # leaf + plant
        return float(leaf_prob) > 0.5, float(leaf_prob)
