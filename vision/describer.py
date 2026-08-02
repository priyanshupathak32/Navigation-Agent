
import torch
from PIL import Image
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

logger = logging.getLogger(__name__)

MOONDREAM_MODEL_ID = "vikhyatk/moondream2"
MOONDREAM_REVISION = "2024-08-26"

NAVIGATION_PROMPT = "Describe any obstacles or hazards visible in this scene in one or two sentences."

class SceneDescriber:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"

    def load(self):
        logger.info(f"Loading Moondream2 on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MOONDREAM_MODEL_ID,
            revision=MOONDREAM_REVISION,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MOONDREAM_MODEL_ID,
            revision=MOONDREAM_REVISION,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()
        logger.info("Moondream2 loaded.")

    def describe(self, frame, prompt: str = None) -> str:
        if self.model is None:
            raise RuntimeError("Call load() before describe().")
        pil_image = Image.fromarray(frame[..., ::-1])  # BGR→RGB
        prompt = prompt or NAVIGATION_PROMPT
        enc = self.model.encode_image(pil_image)
        return self.model.answer_question(enc, prompt, self.tokenizer)