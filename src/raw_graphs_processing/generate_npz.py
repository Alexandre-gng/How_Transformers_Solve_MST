from selection import build_dataset


# 3 to 7 nodes
path_raw = ["graphs/raw/graph" + str(i) + "c.g6" for i in range(3, 8)]

print(f"Raw graphs paths: {path_raw}")

build_dataset(paths=path_raw, n_train=10000, n_test=1000, n_val=0, 
              out_dir="graphs/datasets/data_3_to_7_nodes", seed=0, tree_share=0.02, 
              test_pool_frac=0.30, val_pool_frac=0.1)