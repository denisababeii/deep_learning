# Morgan MLP regression jobs
# I have not saved the jobs since I ran them in the command line so I just reverse engineered them afterwards from the output files
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=64 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=32 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=16 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=5.0e-2 train.epochs=100 train.batch_size=64 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=7.0e-2 train.epochs=100 train.batch_size=64 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=128 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=256 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=500 train.batch_size=16 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=200 train.batch_size=8 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=8 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=8 train.weight_decay=5.0e-1" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=16 train.weight_decay=7.0e-1" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=300 train.batch_size=16 train.weight_decay=7.0e-1" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=300 train.batch_size=16 train.weight_decay=5.0e-1" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=300 train.batch_size=16 train.weight_decay=3.0e-4" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=16 train.weight_decay=3.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=regression, OVERRIDES=model.readout_lr=1.0e-3 train.epochs=100 train.batch_size=16 train.weight_decay=6.0e-2" < finetune.sh