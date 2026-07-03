import torch
import warnings
from .models.nucleic_transformer import HybridNucleicTransformer

warnings.filterwarnings("ignore", category=UserWarning)

class NeuralInferenceEngine:
    def __init__(self, vocab_size, device=None):
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.device_str = self.device.type if isinstance(self.device, torch.device) else self.device
            
        self.model = HybridNucleicTransformer(vocab_size=vocab_size).to(self.device)
        self.model.eval()

        if self.device_str == 'cpu':
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )

        self.is_compiled = False
        try:
            self.model = torch.compile(self.model, mode="reduce-overhead")
            self.is_compiled = True
        except Exception:
            pass

    def predict(self, bpe_tokens, bio_metrics):
        with torch.no_grad():
            input_ids = torch.tensor(bpe_tokens, dtype=torch.long).unsqueeze(0).to(self.device)
            
            # The model expects a context vector of size 3 (e.g. [gc_context, 0, 0])
            if isinstance(bio_metrics, (int, float)):
                bio_metrics_vec = [bio_metrics, 0.0, 0.0]
            elif isinstance(bio_metrics, list):
                bio_metrics_vec = bio_metrics + [0.0] * max(0, 3 - len(bio_metrics))
                bio_metrics_vec = bio_metrics_vec[:3]
            else:
                bio_metrics_vec = [0.0, 0.0, 0.0]
                
            context = torch.tensor([bio_metrics_vec], dtype=torch.float32).to(self.device)
            
            dtype_amp = torch.float16 if self.device_str == 'cuda' else torch.bfloat16
            
            with torch.autocast(device_type=self.device_str, dtype=dtype_amp):
                probability = self.model(input_ids, context).item()
                
        return probability, self.is_compiled
