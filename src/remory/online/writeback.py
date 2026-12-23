"""Teacher-forced, full-vocabulary forward KL for summary-concat checkpoints."""
import torch
from torch.nn import functional as F


class WritebackObjective:
    def __init__(self, target, model, contract, projection_tokens=128):
        self.target = target
        self.model = model
        self.before = tuple(contract["student_summary_before_ids"])
        self.after = tuple(contract["student_summary_after_ids"])
        self.projection_tokens = projection_tokens

    def backward_response(self, event, summary):
        t = self.target
        y = event.target_ids
        body = tuple(summary["ids"])
        if not body or not y or not event.history_ids:
            raise ValueError("summary, history and action must be nonempty")
        context = event.prefix_ids + event.history_ids
        prompt = context + event.opening_ids
        was_training = t.model.training
        try:
            t.model.eval()
            with torch.no_grad():
                raw = t.embed_ids(prompt + y).clone()
                if event.source_memory is not None:
                    raw[:, list(event.source_memory_positions)] = event.source_memory.to(raw)
                states = t.student_hidden(raw, grad=False)
                # Causality keeps the target action out of the history states.
                history = states[:, len(event.prefix_ids):len(context)]
                teacher = states[:, len(prompt)-1:-1].clone()
                left = t.embed_ids(event.prefix_ids + self.before + body)
                queries = t.student_hidden(left, grad=False)[:, -len(body):]
                right = t.embed_ids(self.after + event.opening_ids + y)
        finally:
            t.model.train(was_training)

        residual = self.model(queries, history).to(left)
        inputs = torch.cat((left, residual, right), dim=1)
        student = t.student_hidden(inputs, grad=True)[:, -len(y)-1:-1]
        # Project in chunks so only one pair of vocabulary tensors is live.
        # Backpropagate through the frozen reader once for the entire action.
        probe = student.detach().requires_grad_()
        loss_sum = 0.0
        for i in range(0, len(y), self.projection_tokens):
            span = slice(i, i + self.projection_tokens)
            with torch.no_grad():
                log_p = t.lm_head(teacher[:, span]).float().log_softmax(-1)
            log_q = t.lm_head(probe[:, span]).float().log_softmax(-1)
            loss = F.kl_div(log_q, log_p, reduction="sum", log_target=True)
            loss.backward()
            loss_sum += loss.detach().item()
        student.backward(probe.grad)
        return {"tokens": len(y), "loss_sum": loss_sum}
