"""Local Qwen3.5 image decisions through the project's ModelClient interface."""
import base64
from io import BytesIO
from pathlib import Path
import re

from atlas_harness.core.vlm_agent import ModelResponse


class QwenVision:
    """Single-turn, tool-free JSON client. Load the trusted local checkpoint on first use."""

    def __init__(self, checkpoint, *, device='cpu', four_bit=False):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not (self.checkpoint / 'config.json').is_file() or not any(self.checkpoint.glob('*.safetensors')):
            raise FileNotFoundError(f'missing local Qwen vision checkpoint: {self.checkpoint}')
        if not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device) or (four_bit and device == 'cpu'):
            raise ValueError('use cpu or a CUDA device for Qwen, 4-bit inference requires CUDA')
        self.device = device
        self.four_bit = four_bit
        self.model = None

    def _load(self):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

        local = dict(local_files_only=True, trust_remote_code=False)
        self.processor = AutoProcessor.from_pretrained(self.checkpoint, **local)
        options = {}
        if self.device != 'cpu':
            options['device_map'] = {'': self.device}
        if self.four_bit:
            options['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=['visual', 'lm_head'],
            )
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.checkpoint, **local, use_safetensors=True, attn_implementation='sdpa',
            dtype=torch.float32 if self.device == 'cpu' else torch.bfloat16, **options,
        ).eval()

    def complete(self, messages, tools, *, cancel=None, public_event=None):
        from PIL import Image
        import torch
        from transformers import StoppingCriteriaList

        if tools or [m['role'] for m in messages] != ['system', 'user']:
            raise ValueError('expected a single image decision without tools')
        content, images = [], []
        for block in messages[1]['content']:
            if block['type'] == 'text':
                content.append({'type': 'text', 'text': block['text']})
            elif block['type'] == 'image' and block['scope'] == 'robot_rgb':
                with Image.open(BytesIO(base64.b64decode(block['data'], validate=True))) as image:
                    images.append(image.convert('RGB'))
                content.append({'type': 'image'})
            else:
                raise ValueError('expected robot RGB and text')
        if not images:
            raise ValueError('missing robot RGB')

        def cancelled(*args, **kwargs):
            return cancel.is_set() if hasattr(cancel, 'is_set') else bool(cancel)

        if cancelled():
            return ModelResponse(finish_reason='cancelled')
        if self.model is None:
            self._load()
        prompt = self.processor.apply_chat_template(
            [messages[0], {'role': 'user', 'content': content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.processor(text=prompt, images=images, return_tensors='pt').to(self.model.device)
        start = inputs.input_ids.shape[1]
        context = self.model.config.text_config.max_position_embeddings
        if start >= context:
            raise ValueError('decision exceeds the model context')
        if cancelled():
            return ModelResponse(finish_reason='cancelled')
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_length=context,
                                         stopping_criteria=StoppingCriteriaList([cancelled]))
        tokens = output[0, start:]
        eos = self.model.generation_config.eos_token_id
        if cancelled() or not len(tokens) or int(tokens[-1]) not in (eos if isinstance(eos, list) else [eos]):
            return ModelResponse(finish_reason='incomplete')
        text = self.processor.decode(tokens, skip_special_tokens=True).strip()
        # Some instruction-tuned checkpoints wrap the entire JSON object in Markdown.
        fenced = re.fullmatch(r'```(?:json)?\s*(\{.*\})\s*```', text, re.DOTALL)
        return ModelResponse(content=fenced[1] if fenced else text,
                             usage={'input_tokens': start, 'output_tokens': len(tokens)})
