import numpy as np

from selection import build_dataset, sample_instance

path_raw = ["graphs/raw/graph"+str(i)+"c.g6" for i in range(3, 11)]
print(f"Raw graphs paths: {path_raw}")

build_dataset(paths=path_raw, n_train=100000, n_test=20000, n_val=2500, 
              out_dir="graphs/datasets/data_100k_20k_2500", seed=0, tree_share=0.02, 
              test_pool_frac=0.20, val_pool_frac=0.10)


