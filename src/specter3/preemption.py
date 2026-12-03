"""SIGTERM escape hatch for preemptible jobs: finish the current optimizer step, save a checkpoint, exit 143.

Beaker preemption sends SIGTERM and kills the job after a 5 min grace period. A normal step is ~30 s, but a full
eval pass is ~5 min on its own, so an eval in progress stops between dev sets (PreemptibleSequentialEvaluator)
instead of running to the end. Ranks agree on stopping at callback points every rank reaches (step end,
on_evaluate), so all of them save the same step. Launch through scripts/train_preemptible.sh: torchrun forwards
SIGTERM to its workers but SIGKILLs them 30 s later, so the launcher sends it to the workers itself.
"""
from __future__ import annotations

import logging
import signal

import torch
import torch.distributed as dist
from sentence_transformers.sentence_transformer.evaluation import SequentialEvaluator
from transformers import TrainerCallback

logger = logging.getLogger(__name__)

PREEMPTED_EXIT_CODE = 143  # 128 + SIGTERM


class PreemptionHatch(TrainerCallback):
    """Installs the SIGTERM handler at construction; before training starts a SIGTERM just exits."""

    def __init__(self):
        self.requested = False  # this rank got SIGTERM
        self.preempted = False  # all ranks agreed to stop; main() exits without the final save
        self._training = False
        signal.signal(signal.SIGTERM, self._on_sigterm)

    def _on_sigterm(self, signum, frame):
        if not self._training:
            raise SystemExit(PREEMPTED_EXIT_CODE)  # nothing worth saving yet
        if not self.requested:
            logger.warning("[preemption] SIGTERM received: will checkpoint at the next step boundary and exit")
        self.requested = True

    def _any_rank_requested(self, device) -> bool:
        if not (dist.is_available() and dist.is_initialized()):
            return self.requested
        flag = torch.tensor([int(self.requested)], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def _stop(self, args, state, control):
        self.preempted = True
        control.should_evaluate = False
        control.should_training_stop = True
        # a step-0 checkpoint (SIGTERM during eval_on_start) only costs grace time; resuming from scratch is the same
        control.should_save = state.global_step > 0
        logger.warning("[preemption] stopping at step %d (save=%s)", state.global_step, control.should_save)

    def on_train_begin(self, args, state, control, **kwargs):
        self._training = True

    def on_step_end(self, args, state, control, **kwargs):
        if not self.preempted and self._any_rank_requested(args.device):
            self._stop(args, state, control)
        return control

    def on_evaluate(self, args, state, control, **kwargs):
        # called once per eval dataset on every rank, after the (possibly interrupted) evaluator pass
        if not self.preempted and self._any_rank_requested(args.device):
            self._stop(args, state, control)
        return control


class PreemptibleSequentialEvaluator(SequentialEvaluator):
    """SequentialEvaluator that stops between dev sets once this rank got SIGTERM.

    Evaluators run independently on each rank (no collectives), so the check is local. An interrupted pass
    reports the dev sets it finished but no sequential_score, so a partial mean never looks like a real one.
    """

    def __init__(self, evaluators, hatch: PreemptionHatch, **kwargs):
        super().__init__(evaluators, **kwargs)
        self.hatch = hatch

    def __call__(self, model, output_path: str | None = None, epoch: int = -1, steps: int = -1) -> dict[str, float]:
        # same loop as SequentialEvaluator.__call__, with a check before each dev set
        results, scores = {}, []
        for i, evaluator in enumerate(self.evaluators):
            if self.hatch.requested:
                logger.warning("[preemption] eval interrupted after %d of %d dev sets", i, len(self.evaluators))
                return results
            evaluation = evaluator(model, output_path, epoch, steps)
            if not isinstance(evaluation, dict):
                scores.append(evaluation)
                evaluation = {f"evaluator_{i}": evaluation}
            elif getattr(evaluator, "primary_metric", None) is not None:
                scores.append(evaluation[evaluator.primary_metric])
            else:
                scores.append(evaluation[next(iter(evaluation))])
            results.update(evaluation)
        self.primary_metric = "sequential_score"
        results["sequential_score"] = self.main_score_function(scores) if scores else 0.0
        return results
