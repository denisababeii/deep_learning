# I have not saved the jobs since I ran them in the command line

bsub -env "MODEL=atom_jepa, OVERRIDES=model.freeze_encoder=true, TASK=classification" < finetune.sh
bsub -env "MODEL=atom_jepa, OVERRIDES=model.freeze_encoder=true, model.freeze_epochs=10, TASK=classification" < finetune.sh

# I didn't save all the jobs since I just ran in the command line, but I am attaching the config.json files from the output

# {
#   "task": "classification",
#   "data": "data",
#   "seed": 42,
#   "device": "cuda",
#   "evaluate_test": false,
#   "readout": {
#     "type": "mlp",
#     "hidden_dim": 256,
#     "num_layers": 1,
#     "dropout": 0.2701548693900789
#   },
#   "model": {
#     "name": "atom_jepa",
#     "type": "atom_jepa",
#     "checkpoint": "molecules",
#     "precision": "fp32",
#     "freeze_encoder": true,
#     "freeze_epochs": 5,
#     "encoder_lr": 1e-05,
#     "readout_lr": 0.0010302882290487841
#   },
#   "train": {
#     "epochs": 70,
#     "batch_size": 8,
#     "weight_decay": 0.00017193429579131237,
#     "grad_clip": 1.0
#   },
#   "targets": [
#     "CYP2D6_is_TDI",
#     "CYP3A4_is_TDI"
#   ],
#   "output_dir": "/dtu/blackhole/12/223730/dtu-cyp-project/optuna_runs/classification_trial_0",
#   "versions": {
#     "torch": "2.6.0+cu124",
#     "atom-jepa": "0.3.0",
#     "rdkit": "2026.9.2",
#     "numpy": "2.5.4",
#     "pandas": "2.3.3",
#     "scikit-learn": "1.9.1",
#     "hydra-core": "1.3.2",
#     "descriptastorus": "2.8.0",
#     "lightgbm": "4.6.0"
#   },
#   "preparation": {
#     "config": {
#       "data_revision": "146282d2ce1532f1803679a834a9bec9dac1e482",
#       "seed": 42,
#       "val_fraction": 0.15,
#       "test_fraction": 0.15,
#       "limit": null,
#       "rdkit": "2026.09.2",
#       "protocol": "atom-jepa-0.3.0"
#     },
#     "sha256": {
#       "cyp-challenge-TRAIN_inhibition.csv": "b8f79addd266fb6f9f4c222c5e4e73d926362328b6a8d2841871a54e46bd2278",
#       "cyp-challenge-TRAIN_TDI.csv": "b458f599a792412292664386e8f18adc5d4a4129d6bd212ae80a60fb9b96bb60"
#     },
#     "counts": {
#       "regression": {
#         "train": 3415,
#         "test": 762,
#         "val": 728
#       },
#       "classification": {
#         "train": 3382,
#         "test": 723,
#         "val": 715
#       }
#     },
#     "failed_conformers": 2
#   },
#   "split_sha256": {
#     "train": "ea62d4ba1837c48fd71afb0098ded5f310bb6ea2d184cd682efecd3c08b3a2ca",
#     "val": "a43de0e95ca71826967294c56486429f80de75906703ae5ab4b6922c97f05c6e",
#     "test": "aeacb3cbdbefe2a920fa7420b7ff3628581db64fe0ed50293d926bba031f148d"
#   }
# }

# {
#   "task": "classification",
#   "data": "data",
#   "seed": 42,
#   "device": "cuda",
#   "evaluate_test": false,
#   "readout": {
#     "type": "mlp",
#     "hidden_dim": 512,
#     "num_layers": 3,
#     "dropout": 0.15014139414355882
#   },
#   "model": {
#     "name": "atom_jepa",
#     "type": "atom_jepa",
#     "checkpoint": "molecules",
#     "precision": "fp32",
#     "freeze_encoder": true,
#     "freeze_epochs": 0,
#     "encoder_lr": 1e-05,
#     "readout_lr": 0.002170048579832704
#   },
#   "train": {
#     "epochs": 30,
#     "batch_size": 8,
#     "weight_decay": 4.701671392216342e-05,
#     "grad_clip": 1.0
#   },
#   "targets": [
#     "CYP2D6_is_TDI",
#     "CYP3A4_is_TDI"
#   ],
#   "output_dir": "/dtu/blackhole/12/223730/dtu-cyp-project/optuna_runs/classification_trial_1",
#   "versions": {
#     "torch": "2.6.0+cu124",
#     "atom-jepa": "0.3.0",
#     "rdkit": "2026.9.2",
#     "numpy": "2.5.4",
#     "pandas": "2.3.3",
#     "scikit-learn": "1.9.1",
#     "hydra-core": "1.3.2",
#     "descriptastorus": "2.8.0",
#     "lightgbm": "4.6.0"
#   },
#   "preparation": {
#     "config": {
#       "data_revision": "146282d2ce1532f1803679a834a9bec9dac1e482",
#       "seed": 42,
#       "val_fraction": 0.15,
#       "test_fraction": 0.15,
#       "limit": null,
#       "rdkit": "2026.09.2",
#       "protocol": "atom-jepa-0.3.0"
#     },
#     "sha256": {
#       "cyp-challenge-TRAIN_inhibition.csv": "b8f79addd266fb6f9f4c222c5e4e73d926362328b6a8d2841871a54e46bd2278",
#       "cyp-challenge-TRAIN_TDI.csv": "b458f599a792412292664386e8f18adc5d4a4129d6bd212ae80a60fb9b96bb60"
#     },
#     "counts": {
#       "regression": {
#         "train": 3415,
#         "test": 762,
#         "val": 728
#       },
#       "classification": {
#         "train": 3382,
#         "test": 723,
#         "val": 715
#       }
#     },
#     "failed_conformers": 2
#   },
#   "split_sha256": {
#     "train": "ea62d4ba1837c48fd71afb0098ded5f310bb6ea2d184cd682efecd3c08b3a2ca",
#     "val": "a43de0e95ca71826967294c56486429f80de75906703ae5ab4b6922c97f05c6e",
#     "test": "aeacb3cbdbefe2a920fa7420b7ff3628581db64fe0ed50293d926bba031f148d"
#   }
# }

# {
#   "task": "classification",
#   "data": "data",
#   "seed": 42,
#   "device": "cuda",
#   "evaluate_test": false,
#   "readout": {
#     "type": "mlp",
#     "hidden_dim": 128,
#     "num_layers": 2,
#     "dropout": 0.10133954008699975
#   },
#   "model": {
#     "name": "atom_jepa",
#     "type": "atom_jepa",
#     "checkpoint": "molecules",
#     "precision": "fp32",
#     "freeze_encoder": true,
#     "freeze_epochs": 0,
#     "encoder_lr": 1e-05,
#     "readout_lr": 0.00042275940432426367
#   },
#   "train": {
#     "epochs": 30,
#     "batch_size": 8,
#     "weight_decay": 2.299191870118806e-05,
#     "grad_clip": 1.0
#   },
#   "targets": [
#     "CYP2D6_is_TDI",
#     "CYP3A4_is_TDI"
#   ],
#   "output_dir": "/dtu/blackhole/12/223730/dtu-cyp-project/optuna_runs/classification_trial_2",
#   "versions": {
#     "torch": "2.6.0+cu124",
#     "atom-jepa": "0.3.0",
#     "rdkit": "2026.9.2",
#     "numpy": "2.5.4",
#     "pandas": "2.3.3",
#     "scikit-learn": "1.9.1",
#     "hydra-core": "1.3.2",
#     "descriptastorus": "2.8.0",
#     "lightgbm": "4.6.0"
#   },
#   "preparation": {
#     "config": {
#       "data_revision": "146282d2ce1532f1803679a834a9bec9dac1e482",
#       "seed": 42,
#       "val_fraction": 0.15,
#       "test_fraction": 0.15,
#       "limit": null,
#       "rdkit": "2026.09.2",
#       "protocol": "atom-jepa-0.3.0"
#     },
#     "sha256": {
#       "cyp-challenge-TRAIN_inhibition.csv": "b8f79addd266fb6f9f4c222c5e4e73d926362328b6a8d2841871a54e46bd2278",
#       "cyp-challenge-TRAIN_TDI.csv": "b458f599a792412292664386e8f18adc5d4a4129d6bd212ae80a60fb9b96bb60"
#     },
#     "counts": {
#       "regression": {
#         "train": 3415,
#         "test": 762,
#         "val": 728
#       },
#       "classification": {
#         "train": 3382,
#         "test": 723,
#         "val": 715
#       }
#     },
#     "failed_conformers": 2
#   },
#   "split_sha256": {
#     "train": "ea62d4ba1837c48fd71afb0098ded5f310bb6ea2d184cd682efecd3c08b3a2ca",
#     "val": "a43de0e95ca71826967294c56486429f80de75906703ae5ab4b6922c97f05c6e",
#     "test": "aeacb3cbdbefe2a920fa7420b7ff3628581db64fe0ed50293d926bba031f148d"
#   }
# }

# {
#   "task": "classification",
#   "data": "data",
#   "seed": 42,
#   "device": "cuda",
#   "evaluate_test": false,
#   "readout": {
#     "type": "mlp",
#     "hidden_dim": 256,
#     "num_layers": 3,
#     "dropout": 0.09020290376522053
#   },
#   "model": {
#     "name": "atom_jepa",
#     "type": "atom_jepa",
#     "checkpoint": "molecules",
#     "precision": "fp32",
#     "freeze_encoder": true,
#     "freeze_epochs": 0,
#     "encoder_lr": 1e-05,
#     "readout_lr": 0.0012590334611624224
#   },
#   "train": {
#     "epochs": 100,
#     "batch_size": 8,
#     "weight_decay": 1.5347269840985239e-06,
#     "grad_clip": 1.0
#   },
#   "targets": [
#     "CYP2D6_is_TDI",
#     "CYP3A4_is_TDI"
#   ],
#   "output_dir": "/dtu/blackhole/12/223730/dtu-cyp-project/optuna_runs/classification_trial_3",
#   "versions": {
#     "torch": "2.6.0+cu124",
#     "atom-jepa": "0.3.0",
#     "rdkit": "2026.9.2",
#     "numpy": "2.5.4",
#     "pandas": "2.3.3",
#     "scikit-learn": "1.9.1",
#     "hydra-core": "1.3.2",
#     "descriptastorus": "2.8.0",
#     "lightgbm": "4.6.0"
#   },
#   "preparation": {
#     "config": {
#       "data_revision": "146282d2ce1532f1803679a834a9bec9dac1e482",
#       "seed": 42,
#       "val_fraction": 0.15,
#       "test_fraction": 0.15,
#       "limit": null,
#       "rdkit": "2026.09.2",
#       "protocol": "atom-jepa-0.3.0"
#     },
#     "sha256": {
#       "cyp-challenge-TRAIN_inhibition.csv": "b8f79addd266fb6f9f4c222c5e4e73d926362328b6a8d2841871a54e46bd2278",
#       "cyp-challenge-TRAIN_TDI.csv": "b458f599a792412292664386e8f18adc5d4a4129d6bd212ae80a60fb9b96bb60"
#     },
#     "counts": {
#       "regression": {
#         "train": 3415,
#         "test": 762,
#         "val": 728
#       },
#       "classification": {
#         "train": 3382,
#         "test": 723,
#         "val": 715
#       }
#     },
#     "failed_conformers": 2
#   },
#   "split_sha256": {
#     "train": "ea62d4ba1837c48fd71afb0098ded5f310bb6ea2d184cd682efecd3c08b3a2ca",
#     "val": "a43de0e95ca71826967294c56486429f80de75906703ae5ab4b6922c97f05c6e",
#     "test": "aeacb3cbdbefe2a920fa7420b7ff3628581db64fe0ed50293d926bba031f148d"
#   }
# }