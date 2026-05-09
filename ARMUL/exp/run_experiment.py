"""Command-line entry points for Section 4.1 experiments."""
import pickle
import os
import gc
import numpy as np
import torch
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
path0 = 'ARMUL/'
from ARMUL.exp.experiment import experiment_synthetic, experiment_real
from mtl_attrib.attribution import *

# run synthetic data experiments
def run_synthetic(idx_model, idx_seed, T = 500, L = 10):
    # idx_model: 1 to 3
    # idx_seed: from 1 to 10

    """Run the Section 4.1 synthetic experiment grid."""
    tmp = ['vanilla', 'clustered', 'lowrank']
    setting = tmp[idx_model - 1]


    if setting == 'vanilla':
        K = 1
    if setting == 'clustered':
        K = 3
    if setting == 'lowrank':
        K = 3

    S = 10
    seed_list = np.array(range(1, S + 1)) * 10000 # random seeds
    for i in range(S):
        seed_list[i] = seed_list[i] + (idx_seed - 1) * 1000


    t = 100
    n, m, d = 200, 10, 50
    epsilon_list = [0, 0.2]
    delta_list = [(i / 10) for i in range(11)]

    signal_norm = 2
    sigma = 1
    norm_outliers = 2

    eta = 0.02 # step-size
    lbd_factors = [(2 * i / L) for i in range(1, L + 1)]
    ratios = np.sqrt(d / n) * np.ones(m)
    lbd_list = [factor * ratios for factor in lbd_factors]
    n_fold = 5 # for CV


    ###############################################

    path = path0 + '/results/synthetic_{}'.format(setting)
    if not os.path.exists(path):
        os.makedirs(path)

    for seed in seed_list:
        # detect if this seed has been done
        if os.path.exists( path + '/{}.txt'.format(seed) ):
            print('seed {} is done before'.format(seed))
            continue

        # run the experiment
        print('starting seed {}'.format(seed))
        test = experiment_synthetic(n, m, d)

        results = dict()
        for (u, epsilon) in enumerate(epsilon_list):
            for (v, delta) in enumerate(delta_list):
                test.getsamples(setting = setting, t = t, LOOut = False, remove_class = None, remove_idx = None, K = K, signal_norm = signal_norm, sigma = sigma, delta = delta, epsilon = epsilon, norm_outliers = norm_outliers, seed = seed)
                test.run(lbd_list, n_fold = n_fold, eta = eta, T = T)
                results[(epsilon, delta, 'all')] = test.err
                results[(epsilon, delta, 'S')] = test.err_S

        print('seed {} finished'.format(seed))

        with open(path + '/{}.txt'.format(seed), 'wb') as fp:
            pickle.dump(results, fp)


# run real data experiments
def run_real(idx_model, idx_seed, device='cpu', remove=False, T = 200, L = 10):
    # idx_model: 0 to 3
    # idx_seed: from 1 to 10

    """Run the Section 4.1 HAR experiment grid."""
    tmp = ['STL', 'vanilla', 'clustered', 'lowrank']
    model = tmp[idx_model]

    # list of random seeds
    S = 10
    seed_list = [10000,20000, 30000, 40000, 50000] # random seeds
    # for i in range(S):
    #     seed_list[i] = seed_list[i] + (idx_seed - 1) * 1000

    dataset = 'HAR_binary'
    PCs = 100
    eta = 0.1
    lbd_factors = [0.1]

    path = path0 + '/results/real_{}'.format(model)

    if not os.path.exists(path):
        os.makedirs(path)

    if idx_model > 0:
        if model == 'vanilla':
            model_base = 'DP'
            K_list = [1]
        if model == 'clustered':
            model_base = 'clustered'
            K_list = [2, 3, 4, 5]
        if model == 'lowrank':
            model_base = 'lowrank'
            K_list = [1, 2, 3, 4, 5]

        path_base = path0 + '/results/real_{}_base'.format(model_base)
        if not os.path.exists(path_base):
            os.makedirs(path_base)


    for seed in seed_list:
        # check if this seed has been done
        check_model_seed = os.path.exists( path + '/{}.txt'.format(seed) )
        exists_baseline = (idx_model > 0)
        if exists_baseline:
            check_baseline_seed = os.path.exists( path_base + '/{}.txt'.format(seed) )

        # if check_model_seed:
        #     if not exists_baseline:
        #         print('seed {} is done before'.format(seed))
        #         continue
        #     else: # baseline exists
        #         if check_baseline_seed:
        #             print('seed {} is done before'.format(seed))
        #             continue

        # if ITL, then the experiment is not done yet
        # if not ITL, then either ARMUL or baseline experiment is not done yet

        print('starting seed {}'.format(seed))
        test = experiment_real(dataset, remove=remove, path = 'ARMUL/', PCs = PCs, prop = None, seed = seed)

        if idx_model > 0: # vanilla, clustered or lowrank
            if check_model_seed:
                print('seed {} model {} is done before'.format(seed, model))
            else:
                # new algorithm
                results = []
                for K in K_list:
                    test.run(lbd_factors = lbd_factors, model = model, n_fold = 5, K = K, eta_global = eta, eta_local = eta, eta_B = eta, eta_Z = eta, T_global = T)

                    tmp = [test.results, test.errors_cv]
                    results.append(tmp)
                    print('seed {} K {} finished'.format(seed, K))
                if model == 'vanilla' and remove == False:

                    cosine_similarity = test.models['cosine_similarity']
                    tag_similarity = test.models['tag_similarity']

                    m,mode = 30, 0
                    n_list = np.array( [test.data_train[0][j].shape[0] for j in range(m)] ) # list of sample sizes
                    # n_list_val = np.array( [test.data_test[0][j].shape[0] for j in range(m)] ) # list of sample sizes
                    n_list_val = np.array( [test.data_valid[0][j].shape[0] for j in range(m)] ) # list of sample sizes
                    total_num_val = sum(n_list_val)
                    total_num = sum(n_list)
                    X = [torch.Tensor(x).to(device) for x in test.X]
                    Y = [torch.Tensor(y).to(device) for y in test.y]
                    for i in range(m):
                        test.data_valid[0][i] = (test.data_valid[0][i] - test.X_means.T) / test.X_stds.T
                    X_val = [torch.Tensor(x).to(device) for x in test.data_valid[0]]
                    Y_val = [torch.Tensor(y).to(device) for y in test.data_valid[1]]
                    lbd = test.lbd
                    weight = [torch.from_numpy(w).squeeze().to(device).float() for w in test.models['vanilla']]
                    for w in weight:
                        w.requires_grad=True
                    beta = torch.from_numpy(test.models['vanilla_gamma']).squeeze().to(device).float()
                    beta.requires_grad = True
                    # attribution = compute_attribution(weight, beta, X, Y, test.data_train[0][0].shape[1], None, mode, test.lbd, test.d_out, test.N, device, 'logistic')
                    # influence_score = torch.zeros(m, total_num_val).to(device)
                    # for remove_idx in range(m):
                    #     for class_val in range(m):
                    #         for idx_val in range(n_list_val[class_val]):
                    #             influence_score[remove_idx, sum(n_list_val[:class_val]) + idx_val] = loss_func_1(weight[class_val], X_val[class_val][idx_val], Y_val[class_val][idx_val].squeeze(), beta, lbd[class_val], test.d_out, test.N, 'logistic', device)
                    # test.m = m - 1
                    # torch.cuda.empty_cache()
                    # gc.collect()
                    # for remove_idx in range(m):
                    #     test = experiment_real(dataset, LTO_remove = remove_idx, remove=remove, path = 'ARMUL/', PCs = PCs, prop = None, seed = seed)
                    #     test.run(lbd_factors = lbd_factors, model = model, n_fold = 5, K = K, eta_global = eta, eta_local = eta, eta_B = eta, eta_Z = eta, T_global = T)
                    #     weight = [torch.Tensor(w).squeeze().to(device) for w in test.models['vanilla']]
                    #     beta = torch.Tensor(test.models['vanilla_gamma']).squeeze().to(device)

                    #     def trans_class (m, k):
                    #         if (k < m):
                    #             return k
                    #         else:
                    #             return k-1
                    #     prev = 0
                    #     for class_val in range(m):
                    #         for idx_val in range(n_list_val[class_val]):
                    #             j = prev + idx_val
                    #             if (class_val == remove_idx):
                    #                 influence_score[remove_idx, j] = np.nan
                    #             else:
                    #                 true_class = trans_class(remove_idx, class_val)
                    #                 influence_score[remove_idx, j] -= loss_func_1(weight[true_class], X_val[class_val][idx_val], Y_val[class_val][idx_val].squeeze(), beta, lbd[true_class], None, None, 'logistic', device)
                    #         prev += n_list_val[class_val]
                    #         torch.cuda.empty_cache()
                    #         gc.collect()
                    # torch.save(influence_score, f'{path}/{seed}/LTO.pt')
                    # influence_score = torch.zeros(total_num, total_num_val)
                    # for class_val in range(m):
                    #     sum_val = sum(n_list_val[:class_val])
                    #     for idx_val in range(n_list_val[class_val]):
                    #         loss = loss_func_1(weight[class_val], X_val[class_val][idx_val], Y_val[class_val][idx_val].squeeze(), beta, test.lbd[class_val], test.d_out, test.N, 'logistic', device)
                    #         loss.backward()
                    #         for class_train in range(m):
                    #             sum_train = sum(n_list[:class_train])
                    #             for idx_train in range(n_list[class_train]):
                    #                 influence_score[sum_train + idx_train][sum_val + idx_val] = weight[class_val].grad @ attribution[class_train][idx_train][class_val]
                    #         weight[class_val].grad.data.zero_()
                    #         torch.cuda.empty_cache()
                    #         gc.collect()
                    os.makedirs(f'{path}/{seed}', exist_ok=True)
                    torch.save(cosine_similarity, f'{path}/{seed}/cosine_similarity.pt')
                    torch.save(tag_similarity, f'{path}/{seed}/tag_similarity.pt')
                    # torch.save(influence_score, f'{path}/{seed}/norm.pt')
                with open(path + '/{}_{}.txt'.format(seed, remove), 'wb') as fp:
                    pickle.dump(results, fp)

            if check_baseline_seed:
                print('seed {} baseline {} is done before'.format(seed, model_base))
            else:
                # baseline
                test.run_baseline(model = model_base, K_list = K_list, eta = eta, eta_B = eta, eta_Z = eta, T = T)
                results_base = [test.results_baseline, test.errors_cv_baseline]

                with open(path_base + '/{}.txt'.format(seed), 'wb') as fp:
                    pickle.dump(results_base, fp)

        else: # ITL
            K_list = [1]
            test.run_baseline(model = model, K_list = K_list, eta = eta, eta_B = eta, eta_Z = eta, T = T)

            results_base = [test.results_baseline, test.errors_cv_baseline]

            with open(path + '/{}_{}.txt'.format(seed, remove), 'wb') as fp:
                pickle.dump(results_base, fp)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Section 4.1 synthetic or HAR experiments.")
    parser.add_argument("--experiment", choices=["synthetic", "har"], required=True)
    parser.add_argument("--idx-model", type=int, default=1, help="Synthetic: 1=vanilla, 2=clustered, 3=lowrank. HAR: 0=STL, 1=vanilla, 2=clustered, 3=lowrank.")
    parser.add_argument("--idx-seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--lambda-grid-size", type=int, default=10)
    parser.add_argument("--remove", action="store_true")
    args = parser.parse_args()

    if args.experiment == "synthetic":
        run_synthetic(
            idx_model=args.idx_model,
            idx_seed=args.idx_seed,
            T=500 if args.iterations is None else args.iterations,
            L=args.lambda_grid_size,
        )
    else:
        run_real(
            idx_model=args.idx_model,
            idx_seed=args.idx_seed,
            device=args.device,
            remove=args.remove,
            T=200 if args.iterations is None else args.iterations,
            L=args.lambda_grid_size,
        )

