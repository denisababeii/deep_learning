# Initial exploration (number of estimators)
bsub -env "MODEL=morgan_rdkit_lgbm, TASK=classification, OVERRIDES=model.params.n_estimators=3000" < finetune.sh
bsub -env "MODEL=morgan_rdkit_lgbm, TASK=classification, OVERRIDES=model.params.n_estimators=5000" < finetune.sh
bsub -env "MODEL=morgan_rdkit_lgbm, TASK=classification, OVERRIDES=model.params.n_estimators=10000" < finetune.sh

# Further exploration (full grid search; 81 configurations) with fixed number of estimators (5000)
# Exploring learning rate, tree complexity and L2 regularization
for leaves in 15 31 62; do
    for lr in 0.01 0.03 0.1; do
        for samples in 10 20 50; do
            for lambda in 0.1 1.0 10.0; do

                bsub -W 12:00 \
                    -J "lgbm_${leaves}_${lr}_${samples}_${lambda}" \
                    -env "MODEL=morgan_rdkit_lgbm,TASK=classification,OVERRIDES=model.params.n_estimators=5000 model.params.num_leaves=${leaves} model.params.learning_rate=${lr} model.params.min_child_samples=${samples} model.params.reg_lambda=${lambda}" \
                    < finetune.sh

            done
        done
    done
done