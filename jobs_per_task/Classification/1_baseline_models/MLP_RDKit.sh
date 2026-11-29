# Initial exploration (simple, 1 thing at a time)
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout=mlp" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout=linear" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=model.readout_lr=1.0e-1" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=model.readout_lr=1.0e-2" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=model.readout_lr=1.0e-4" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=model.readout_lr=1.0e-5" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=16" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=32" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=128" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.weight_decay=1.0e-1" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.weight_decay=1.0e-3" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.weight_decay=1.0e-4" < finetune.sh

# Further exploration (considering readout changes as well as results of validation tests)

# Different MLPs with default
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout.hidden_dim=128" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout.hidden_dim=256" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout.hidden_dim=1024" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout.num_layers=2" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout.num_layers=4" < finetune.sh

# Dropout
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout.dropout=0.0" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout.dropout=0.3" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=readout.dropout=0.5" < finetune.sh

# Change of batch size, considering the trend of results from the validations tests
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=512" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 model.readout_lr=3.0e-3" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=512 model.readout_lr=3.0e-3" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 train.weight_decay=1.0e-3" < finetune.sh

# Changing the architecture on top of the best batch size
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 readout.hidden_dim=1024" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 readout.hidden_dim=256" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 readout.num_layers=4" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 readout.num_layers=2" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 readout.dropout=0.0" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 readout.dropout=0.3" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=train.batch_size=256 readout.dropout=0.5" < finetune.sh

# Change in scaling
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=model.scaling=quantile" < finetune.sh
bsub -env "MODEL=rdkit_mlp, TASK=classification, OVERRIDES=model.scaling=standard" < finetune.sh