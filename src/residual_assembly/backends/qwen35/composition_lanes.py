"""Resolve and trace run-local artifacts for scheduled composition."""

from contextlib import nullcontext
from dataclasses import dataclass, field

import torch

from ...compiler import composition_plan as plan
from .composition import Residual, _bindings
from .composition_attention import capture_heads
from .operators.operator_hooks import digest


@dataclass
class Lane:
    """One source generation. Only render() materializes trace payloads on the host."""

    call: dict
    prompt: torch.Tensor
    sources: list
    export: str
    captures: dict
    replacements: dict
    source_index: int = 0
    heads: dict = field(default_factory=dict)
    attention: dict = field(default_factory=dict)
    winners: list = field(default_factory=list)
    saved: list = field(default_factory=list)
    writes: list = field(default_factory=list)
    finite: list = field(default_factory=list)
    logits_finite: list = field(default_factory=list)

    @classmethod
    def resolve(cls, engine, call, streams, source_index=0, attention=None):
        terms, sources = [], []
        size = 0
        for ref in call["prompt"]:
            if isinstance(ref, dict):
                address = attention[ref["name"]]
                ids = address.token_for(engine)
                source = dict(artifact=ref["name"], producer=address.origin["generation"], address=address)
            else:
                producer, ids = streams[ref]
                source = dict(artifact=ref, producer=producer)
            end = size + ids.numel()
            source["prompt_range"] = [size, end]
            sources.append(source)
            terms.append(ids)
            size = end
        if size + call["limit"] - 1 > engine.body.config.max_position_embeddings:
            raise ValueError(f'{call["name"]} exceeds the checkpoint context window')
        export, captures, replacements, heads = _bindings(call)
        prompt = terms[0] if len(terms) == 1 else torch.cat(terms)
        return cls(call, prompt, sources, export, captures, replacements, source_index,
                   heads, {} if attention is None else attention)

    def observe(self, engine, step):
        if step in self.heads:
            return capture_heads(engine, self.heads[step], self.call["name"], self.prompt, self.winners, self.attention)
        return nullcontext()

    def missing_binding(self, emitted_count):
        decisions = self.captures.keys() | self.replacements.keys() | self.heads.keys()
        return any(step >= emitted_count for step in decisions)

    def at_head(self, engine, step, native, residuals):
        row = native
        if step in self.replacements:
            donor = residuals[self.replacements[step]]
            row = donor.for_head(engine, native)
            self.writes.append((step, donor, native.detach().clone()))
        if step in self.captures:
            name = self.captures[step]
            saved = row.detach().clone()
            origin = dict(artifact=name, generation=self.call["name"], decision=step,
                          prediction_position=self.prompt.numel() - 1 + step, site=plan.SITE,
                          shape=list(saved.shape), dtype=str(saved.dtype))
            residuals[name] = Residual(engine.model, saved, origin)
            self.saved.append(residuals[name])
        return row

    def render(self, eos):
        native_ok = torch.stack(self.finite).tolist()
        logits_ok = torch.stack(self.logits_finite).tolist() if self.logits_finite else [True] * len(native_ok)
        for valid_row, valid_logits in zip(native_ok, logits_ok):
            if not valid_row:
                raise ValueError("Nonfinite final normalized prediction state")
            if not valid_logits:
                raise ValueError("Nonfinite vocabulary logits")
        if self.missing_binding(len(self.winners)):
            raise ValueError(f'{self.call["name"]} reached EOS before a declared binding')
        emitted = torch.stack(self.winners).tolist()
        prompt_ids = self.prompt.tolist()
        for donor in self.saved:
            donor.origin.update(emitted_id=emitted[donor.origin["decision"]], sha256=digest(donor.row.cpu()))
        captures = [d.origin for d in self.saved]
        for bindings in self.heads.values():
            for binding in bindings:
                captures.append(self.attention[binding["name"]].render_capture(prompt_ids, emitted))
        sources = [dict(s, address=s["address"].render_read()) if "address" in s else s for s in self.sources]
        writes = []
        for step, donor, native in self.writes:
            writes.append(dict(artifact=self.replacements[step], origin=donor.origin, decision=step,
                               prediction_position=self.prompt.numel() - 1 + step, site=plan.SITE,
                               native_sha256=digest(native.cpu()), applied_sha256=donor.origin["sha256"],
                               delta_l2=float((donor.row.float() - native.float()).norm())))
        steps = [dict(source_token_position=None, emitted=token,
                      input_ids=prompt_ids if step == 0 else [emitted[step - 1]])
                 for step, token in enumerate(emitted)]
        return dict(name=self.call["name"], prompt_sources=sources, token_artifact=self.export,
                    captures=captures, replacements=writes, tokens=emitted,
                    steps=steps, stop="EOS" if emitted[-1] == eos else "budget")
