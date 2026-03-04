"""
Module de génération de descriptions de produits mode avec GPT-2 fine-tuné.
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from pathlib import Path
from loguru import logger


class DescriptionGenerator:
    """Génère des descriptions de produits mode à partir d'un modèle GPT-2 fine-tuné."""

    def __init__(self, model_path: str = "models/description_generator", device: str = "cpu"):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.model = None
        self.tokenizer = None

    def load(self) -> bool:
        """Charge le modèle et le tokenizer. Retourne True si réussi."""
        try:
            if not self.model_path.exists():
                logger.warning(f"Modèle de description introuvable: {self.model_path}")
                return False

            logger.info(f"Chargement du générateur de descriptions depuis {self.model_path}...")
            self.tokenizer = GPT2Tokenizer.from_pretrained(str(self.model_path))
            self.model = GPT2LMHeadModel.from_pretrained(str(self.model_path))
            self.model.to(self.device)
            self.model.eval()

            logger.success("Générateur de descriptions chargé avec succès")
            return True
        except Exception as e:
            logger.error(f"Erreur chargement générateur de descriptions: {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def generate(self, category: str, subcategory: str) -> str:
        """
        Génère une description de produit.

        Args:
            category: Catégorie du produit (ex: "Vêtements")
            subcategory: Sous-catégorie du produit (ex: "Robes")

        Returns:
            Description générée en français
        """
        if not self.is_loaded:
            raise RuntimeError("Le modèle de génération n'est pas chargé")

        prompt = f"<|startoftext|>[Catégorie: {category}] [Sous-catégorie: {subcategory}]"

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                input_ids,
                max_new_tokens=80,
                temperature=0.8,
                top_p=0.9,
                top_k=50,
                do_sample=True,
                repetition_penalty=1.2,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(output[0], skip_special_tokens=False)

        generated = generated.replace("<|startoftext|>", "").replace("<|endoftext|>", "").replace("<|pad|>", "")

        prefix = f"[Catégorie: {category}] [Sous-catégorie: {subcategory}]"
        if prefix in generated:
            generated = generated[generated.index(prefix) + len(prefix):]

        return generated.strip()


description_generator: DescriptionGenerator | None = None
