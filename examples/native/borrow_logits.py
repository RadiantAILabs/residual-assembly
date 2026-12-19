"""Use a captured RA row in one HF call's logits processor."""

from residual_assembly.runtime.native_program import Deployment


def borrow_logits(read_ids, donor):
    import torch

    head = donor.model.get_output_embeddings()
    prompt = torch.tensor([read_ids], dtype=torch.long, device=donor.row.device)

    def project_donor(input_ids, scores):
        # The .ra call has one new-token decision and runs on this same model.
        return head(donor.row.unsqueeze(0)).to(scores).expand_as(scores)

    return {"input_ids": prompt, "logits_processor": [project_donor]}


def deployment():
    return Deployment(projections={"borrow_logits": borrow_logits})
