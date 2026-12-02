bsub -env "MODEL=monroe, TASK=classification" < finetune.sh
bsub -env "MODEL=monroe, TASK=classification, OVERRIDES=train.epochs=40" < finetune.sh
bsub -env "MODEL=monroe, TASK=classification, OVERRIDES=train.epochs=80" < finetune.sh
bsub -env "MODEL=monroe, TASK=classification, OVERRIDES=model.freeze_encoder=true train.epochs=40" < finetune.sh
bsub -env "MODEL=monroe, TASK=classification, OVERRIDES=model.freeze_encoder=true train.epochs=80" < finetune.sh