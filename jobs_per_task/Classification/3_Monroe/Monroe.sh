bsub -env "MODEL=monroe, TASK=classification" < finetune.sh
bsub -env "MODEL=monroe, TASK=classification, OVERRIDES=model.freeze_encoder=true train.epochs=40 model.freeze_epochs=10" < finetune.sh
bsub -env "MODEL=monroe, TASK=classification, OVERRIDES=model.freeze_encoder=true train.epochs=40 model.freeze_epochs=20" < finetune.sh
bsub -env "MODEL=monroe, TASK=classification, OVERRIDES=model.freeze_encoder=true train.epochs=80 model.freeze_epochs=40" < finetune.sh