# Morgan + RDKit MLP classification jobs.
# Commands for reproducing the experiments.

bsub -J 'morgan_rdkit_classification_smoke' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=2' < finetune.sh
bsub -J 'morgan_rdkit_classification_default' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100' < finetune.sh
bsub -J 'morgan_rdkit_classification_lower_lr' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100 model.readout_lr=0.0003' < finetune.sh
bsub -J 'morgan_rdkit_classification_higher_lr' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100 model.readout_lr=0.003' < finetune.sh
bsub -J 'morgan_rdkit_classification_narrower' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100 readout.hidden_dim=256' < finetune.sh
bsub -J 'morgan_rdkit_classification_shallower' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100 readout.num_layers=2' < finetune.sh
bsub -J 'morgan_rdkit_classification_more_dropout' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100 readout.dropout=0.3' < finetune.sh
bsub -J 'morgan_rdkit_classification_less_weight_decay' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100 train.weight_decay=0.001' < finetune.sh
bsub -J 'morgan_rdkit_classification_larger_batch' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100 train.batch_size=128' < finetune.sh
bsub -J 'morgan_rdkit_classification_combined' -env 'MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=evaluate_test=false train.epochs=100' < finetune.sh
