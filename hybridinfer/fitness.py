"""B1 greedy generation and independent teacher forcing for the local decoder."""
from dataclasses import asdict
from time import perf_counter_ns

import torch

from .core.engine import Engine
from .core.timing import delivery_stats
from .models.local import EngineConfig


class LocalWorker:
    """Use the same infer/score contract as GLM54Worker, without vLLM."""

    def __init__(self, options, *, packed_decode=False):
        if type(packed_decode) is not bool:
            raise ValueError("packed_decode must be boolean")
        self.engine = Engine(EngineConfig(**options), packed_decode=packed_decode)

    def identity(self):
        cfg = asdict(self.engine.config)
        cfg.pop("prefill_chunk")
        cfg.update(device=str(self.engine.device), dtype=str(self.engine.dtype))
        return cfg

    def close(self):
        self.engine.close()

    def infer(self, request):
        ids, n = request["prompt"], request["max_tokens"]
        if type(n) is not int or n < 1 or request.get("ignore_eos") is not True:
            raise ValueError("expected positive fixed-length greedy generation")
        engine = self.engine
        engine.reset()
        engine.clear_prefixes()
        engine.synchronize()
        tokens, deliveries = [], []
        start = perf_counter_ns()
        hits, = engine.admit([ids])
        for _ in range(n):
            tokens.append(engine.step()[0])
            deliveries.append((perf_counter_ns(), 1))
        metrics = delivery_stats(deliveries, start, deliveries[-1][0], n)
        metrics["packets"] = [[(t - start) / 1e6, count] for t, count in deliveries]
        return dict(prompt_ids=list(ids), token_ids=tokens, hits=hits, metrics=metrics)

    @torch.inference_mode()
    def score(self, prompt_ids, output_ids):
        """Evaluate z(prefix) on the candidate's prefix, never the judge's argmax."""
        engine = self.engine
        cfg = engine.config
        for ids in (prompt_ids, output_ids):
            if not isinstance(ids, list) or not ids or any(
                    type(t) is not int or not 0 <= t < cfg.vocab_size for t in ids):
                raise ValueError("invalid judge token IDs")
        if len(prompt_ids) + len(output_ids) > cfg.max_seq_len:
            raise ValueError("context length exceeded")
        ids = torch.tensor([prompt_ids + output_ids], device=engine.device, dtype=torch.long)
        history = torch.zeros_like(engine.pages.data[:1])
        valid = torch.zeros(1, device=engine.device, dtype=torch.long)
        # The hidden state at the last prompt token predicts output_ids[0].
        offset = 0
        gaps = []
        for chunk in ids[:, :-1].split(cfg.prefill_chunk, dim=1):
            hidden, history, valid = engine.model.prefill(chunk, history, valid, all_hidden=True)
            end = offset + chunk.size(1)
            first = max(len(prompt_ids) - 1, offset)
            if first < end:
                logits = engine.model.logits(hidden[:, first-offset:]).float()
                emitted = ids[:, first+1:end+1, None]
                gaps.append(logits.amax(-1) - logits.gather(-1, emitted).squeeze(-1))
            offset = end
        result = torch.cat(gaps, dim=1)
        if not torch.isfinite(result).all().item():
            raise ValueError("non-finite reference gap")
        return result[0].tolist()
