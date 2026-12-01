"""Fixed noisy-target training, with budget checks and inspectable interruption state."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..paper_evidence_v1.metrics import MetricAccumulator
from .budget import BudgetExhausted


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def atomic_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def prepare(batch, device):
    return (batch['input'].to(device, dtype=torch.float32).contiguous(memory_format=torch.channels_last),
            batch['target'].to(device, dtype=torch.float32))


@torch.no_grad()
def evaluate(model, dataset, batch_size, budget, collect_predictions=False):
    """FP32 validation; model selection only sees noisy-target reconstruction MSE."""
    model.eval()
    device = next(model.parameters()).device
    accumulator, predictions, indices = MetricAccumulator(), [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0):
        budget.check()
        x, y = prepare(batch, device)
        # Explicitly disable AMP even when a caller has an outer autocast context.
        with torch.autocast(device.type, enabled=False):
            result = model(x)
        if not torch.isfinite(result).all():
            raise FloatingPointError('Nonfinite FP32 validation prediction')
        accumulator.update(result, y, batch['frame_index'])
        if collect_predictions:
            predictions.append(result[:, 0].cpu().numpy())
            indices.extend(batch['frame_index'].tolist())
    summary = accumulator.summary()
    if collect_predictions:
        return summary, np.concatenate(predictions), indices
    return summary


def train(model, datasets, settings, output, budget, contract):
    """No automatic continuation or overwrite of a partial run.

    latest.pt contains optimizer/scaler/RNG/epoch permutation and next batch,
    so an interrupted run can be audited and explicitly resumed in later work.
    A CPU device is used only by software tests, never the scientific CLI.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    device = next(model.parameters()).device
    seed_run(contract['seed'])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['lr'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, settings['step_size'], settings['gamma'])
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    history, best, best_epoch = [], float('inf'), None
    epoch, next_batch, permutation = 0, 0, []
    report = dict(status='running', contract=contract, history=history)

    def checkpoint():
        return dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                    epoch=epoch, next_batch=next_batch, permutation=permutation,
                    best_validation_mse=best, best_epoch=best_epoch, history=history,
                    python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                    contract=contract)

    save_json(output/'contract.json', contract)
    try:
        for epoch in range(settings['epochs']):
            model.train()
            permutation = torch.randperm(len(datasets['train'])).tolist()
            next_batch, train_sum, train_count = 0, 0., 0
            loader = DataLoader(Subset(datasets['train'], permutation), batch_size=settings['batch_size'],
                                shuffle=False, drop_last=False, num_workers=0)
            for batch in loader:
                budget.check()
                x, y = prepare(batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    prediction = model(x)
                    loss = torch.nn.functional.mse_loss(prediction.float(), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite noisy-target training MSE')
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_sum += float(loss.detach())*len(x)
                train_count += len(x)
                next_batch += 1
            validation = evaluate(model, datasets['val'], settings['batch_size'], budget)
            value = validation['mean_normalised_mse']
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite validation MSE')
            if value < best:
                best, best_epoch = value, epoch + 1
                atomic_checkpoint(output/'best.pt', dict(model=model.state_dict(), epoch=best_epoch,
                                  validation=validation, contract=contract))
            history.append(dict(epoch=epoch+1, train_frames=train_count, train_mse=train_sum/train_count,
                                validation=validation, lr=optimizer.param_groups[0]['lr']))
            scheduler.step()
            atomic_checkpoint(output/'latest.pt', checkpoint())
            save_json(output/'history.json', history)
        report.update(status='completed', best_epoch=best_epoch, best_validation_mse=best)
    except BaseException as error:
        report.update(status='budget_exhausted' if isinstance(error, BudgetExhausted) else 'interrupted',
                      error=repr(error), epoch=epoch+1, next_batch=next_batch)
        atomic_checkpoint(output/'latest.pt', checkpoint())
        raise
    finally:
        save_json(output/'result.json', report)
    return report
