# Regression for Monroe model

# First trial with freeze encoder true and false to see the differences
bsub -q gpuv100 -W 08:00 -env "MODEL=monroe, TASK=regression, OVERRIDES=train.epochs=40" < finetune.sh
$ bsub -q gpuv100 -W 06:00 -env "MODEL=monroe, TASK=regression, OVERRIDES=train.epochs=40 model.freeze_encoder=true" < finetune.sh

# Last trial for regression task with monroe model. Use of the best hyperparameters found in baseline and Atom-JEPA
F="train.epochs=40 model.freeze_encoder=true"
bsub -q gpuv100 -W 06:00 -env "MODEL=monroe, TASK=regression, OVERRIDES=$F readout.hidden_dim=1024 readout.num_layers=4" < finetune.sh
bsub -q gpuv100 -W 06:00 -env "MODEL=monroe, TASK=regression, OVERRIDES=$F readout.hidden_dim=2048" < finetune.sh
bsub -q gpuv100 -W 06:00 -env "MODEL=monroe, TASK=regression, OVERRIDES=$F model.readout_lr=3.0e-3 train.epochs=80" < finetune.sh