"""Offline phrase detector for Walker. No downloads or model loads on import."""
from pathlib import Path

import numpy as np


class GroundingDino:
    """Ground one English noun phrase in the full, unmodified head RGB frame."""

    def __init__(self, checkpoint, *, device='cpu'):
        self.device = device
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not (self.checkpoint / 'model.safetensors').is_file():
            raise FileNotFoundError(f'missing local Grounding DINO checkpoint: {self.checkpoint}')
        self.model = None

    def boxes(self, rgb, query):
        """Return (confidence, [left, top, right, bottom]) in original pixel coordinates."""
        import torch

        if self.model is None:
            try:
                from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor
            except ImportError as exc:
                raise RuntimeError('Walker language navigation requires transformers==5.5.0') from exc
            self.processor = GroundingDinoProcessor.from_pretrained(self.checkpoint, local_files_only=True)
            self.model = GroundingDinoForObjectDetection.from_pretrained(
                self.checkpoint, local_files_only=True, use_safetensors=True, disable_custom_kernels=True,
            ).to(self.device).eval()

        # A single class prompt can label a featureless floor with the requested
        # noun. Include competing concepts, but score only the requested phrase.
        box = query.split()[-1] in ('box', 'crate', 'cube', 'block')
        prompt = query + ('. floor.' if box else '. rectangular box. cube. floor. wall.')
        inputs = self.processor(images=rgb, text=prompt, return_tensors='pt',
                                size={'shortest_edge': 384, 'longest_edge': 640})
        if inputs.input_ids.shape[1] > self.model.config.max_text_len:
            raise ValueError('target phrase exceeds the Grounding DINO text encoder context')
        with torch.inference_mode():
            outputs = self.model(**inputs.to(self.device))
        tokens = len(self.processor.tokenizer.tokenize(query))
        scores = outputs.logits[0, :, 1:1+tokens].sigmoid().mean(dim=1).cpu()
        boxes = outputs.pred_boxes[0].cpu().numpy()
        h, w = rgb.shape[:2]
        results = []
        for i in torch.where(scores >= (.32 if box else .45))[0]:
            x, y, dx, dy = boxes[i] * [w, h, w, h]
            bounds = np.clip([x - dx/2, y - dy/2, x + dx/2, y + dy/2], 0, [w, h, w, h])
            results.append((float(scores[i]), bounds.tolist()))
        return results
