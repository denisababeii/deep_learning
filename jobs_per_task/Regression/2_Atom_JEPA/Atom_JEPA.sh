## First step (batch)

# Quick look to the freeze and seed change (exploratory)
# The seed change was entirely optional as the original project mention to use a specific one (42)
for S in 42 1 2; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=model.precision=bf16 seed=$S" < finetune.sh
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=model.precision=bf16 model.freeze_encoder=true seed=$S" < finetune.sh
  bsub -env "MODEL=atom_jepa, TASK=classification, OVERRIDES=model.precision=bf16 seed=$S" < finetune.sh
  bsub -env "MODEL=atom_jepa, TASK=classification, OVERRIDES=model.precision=bf16 model.freeze_encoder=true seed=$S" < finetune.sh
done

## Second step (hyperparameters)

# NOTE: First I tried to use the bf16 precision as it was faster, however it proved to be inapropiate due
# to the limited job space in the HPC. So fp32 is a better option.

#B="model.precision=bf16"
B="model.precision=fp32"

# Encoder learning rate:
for LR in 3.0e-6 3.0e-5 1.0e-4 3.0e-4; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B model.encoder_lr=$LR" < finetune.sh
done

# Epochs:
for E in 10 30 40; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B train.epochs=$E" < finetune.sh
done

# Weight decay:
for WD in 1.0e-3 1.0e-2 5.0e-2; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B train.weight_decay=$WD" < finetune.sh
done

# Readout dropout:
for DO in 0.0 0.3 0.5; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B readout.dropout=$DO" < finetune.sh
done

# Readout learning rate:
for RL in 3.0e-4 3.0e-3 1.0e-2; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B model.readout_lr=$RL" < finetune.sh
done

# Batch size:
for BS in 4 16 32; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B train.batch_size=$BS" < finetune.sh
done

# Readout architecture:
bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B readout=linear" < finetune.sh
for HD in 256 1024; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B readout.hidden_dim=$HD" < finetune.sh
done
for NL in 2 4; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B readout.num_layers=$NL" < finetune.sh
done

# Gradient clipping:
for GC in 0.5 5.0; do
  bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B train.grad_clip=$GC" < finetune.sh
done

## Third step
# The two best options (atomejepa_second) combined
bsub -q gpuv100 -W 10:00 -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B train.batch_size=4 train.epochs=40" < finetune.sh

# Check with a lower batch size (trend is that lower is better)
bsub -q gpuv100 -W 10:00 -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B train.batch_size=2 train.epochs=40" < finetune.sh


## Fourth step (conformers and regularization)
# Conformer control
bsub -q gpuv100 -W 20:00 -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=model.precision=fp32 train.batch_size=4 train.epochs=40 train.l2sp_alpha=0.0" < finetune.sh

# L2-SP regularization sweep
B="model.precision=fp32 train.batch_size=4 train.epochs=40"
for A in 1.0e-4 1.0e-3 1.0e-2 1.0e-1; do
  bsub -q gpuv100 -W 20:00 -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=$B train.l2sp_alpha=$A" < finetune.sh
done

# Batch size change to 8 to see if it goes against the trend (lower is better)
bsub -q gpuv100 -W 20:00 -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=model.precision=fp32 train.batch_size=8 train.epochs=40 train.l2sp_alpha=0.0" < finetune.sh

# Increase of epochs to 80 to see if it gives better results
bsub -q gpuv100 -W 20:00 -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=model.precision=fp32 train.batch_size=4 train.epochs=80 train.l2sp_alpha=0.0" < finetune.sh