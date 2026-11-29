# Morgan MLP classification jobs
# I have not saved the jobs since I ran them in the command line so I just reverse engineered them afterwards from the output files 
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.weight_decay=1.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=32 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=16 train.weight_decay=6.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=16 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=16 train.weight_decay=4.9e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=16 train.weight_decay=4.5e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=48 train.weight_decay=4.5e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=48 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=8 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=8 train.epochs=200 train.weight_decay=5.0e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=8 train.epochs=200 train.weight_decay=4.5e-2" < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification, OVERRIDES=train.batch_size=48 train.epochs=200 train.weight_decay=5.0e-2" < finetune.sh