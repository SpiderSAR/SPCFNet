"""Train the full SPCF-Net configuration by default."""
from train_ablations import main

if __name__ == "__main__":
    main(default_groups=["E2"])
